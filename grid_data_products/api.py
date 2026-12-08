"""FastAPI service over the data-products platform.

Access is role-based, mirroring Unity Catalog grants. Callers pass a
role in the ``X-Role`` header: ``data_engineer``, ``data_steward``,
``analyst`` or ``business_user`` (default). Analysts and business users
can read published gold products only; bronze/silver and the quarantine
audit trail are restricted to engineers and stewards.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel

from . import generate
from .catalog import AccessDenied
from .contracts import load_contracts
from .pipeline import Pipeline
from .rag import AILayer
from .registry import AIRegistry

CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "contracts"


class AskRequest(BaseModel):
    question: str


class LifecycleScoreRequest(BaseModel):
    model: str = "churned"
    customers: list[dict]


class SpoForecastRequest(BaseModel):
    feeder_id: str
    date: str
BATCHES = {
    "batch_clean": (generate.batch_clean, date(2026, 11, 30)),
    "batch_defect": (generate.batch_defect, date(2026, 12, 1)),
}


def _role(x_role: str | None) -> str:
    return x_role or "business_user"


def create_app(root: str | None = None, bootstrap: bool = True) -> FastAPI:
    root = root or os.environ.get("GRID_DATA_ROOT", "platform_data")
    pipeline = Pipeline(root, load_contracts(CONTRACTS_DIR))
    if bootstrap and not pipeline.runs():
        pipeline.run("batch_clean", generate.batch_clean(), date(2026, 11, 30))
        pipeline.run("batch_defect", generate.batch_defect(), date(2026, 12, 1))

    app = FastAPI(title="Grid Data Products Platform", version="1.1.0")
    app.state.pipeline = pipeline
    _ai_layer: list = []

    def ai_layer() -> AILayer:
        """Built lazily over the pipeline's current published state."""
        if not _ai_layer:
            _ai_layer.append(AILayer(pipeline))
        return _ai_layer[0]

    def denied(exc: AccessDenied):
        raise HTTPException(status_code=403, detail=str(exc))

    @app.get("/health")
    def health():
        return {"status": "ok", "products": len(pipeline.catalog.list_products("data_engineer"))}

    @app.get("/catalog/products")
    def products(x_role: str | None = Header(default=None)):
        try:
            return pipeline.catalog.list_products(_role(x_role))
        except AccessDenied as exc:
            denied(exc)

    @app.get("/catalog/products/{name}")
    def product(name: str, x_role: str | None = Header(default=None)):
        try:
            entry = pipeline.catalog.get(name)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown product: {name}")
        contract = pipeline.contracts[name]
        return {**entry, "contract_gates": contract["gates"]}

    @app.get("/products/{name}/data")
    def product_data(name: str, limit: int = Query(default=50, le=500),
                     version: int | None = None,
                     x_role: str | None = Header(default=None)):
        role = _role(x_role)
        try:
            entry = pipeline.catalog.get(name)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown product: {name}")
        if version is not None and role not in ("data_engineer", "data_steward"):
            raise HTTPException(status_code=403, detail="versioned reads are restricted to engineers and stewards")
        read_version = version or entry["published_version"]
        if read_version is None:
            raise HTTPException(status_code=409, detail=f"product {name} has no published version")
        rows = pipeline.lakehouse.read("gold", entry["table"]["name"], version=read_version)
        return {"product": name, "version": read_version, "rows": rows[:limit], "row_count": len(rows)}

    @app.get("/ops/quarantine")
    def quarantine(x_role: str | None = Header(default=None)):
        role = _role(x_role)
        try:
            pipeline.catalog.require_read(role, "silver")
        except AccessDenied as exc:
            denied(exc)
        rows = pipeline.lakehouse.read("silver", "meter_readings_quarantine")
        from collections import Counter

        return {"rows": rows, "row_count": len(rows),
                "histogram": dict(Counter(r["quarantine_reason"] for r in rows))}

    @app.get("/quality/report")
    def quality_report():
        runs = pipeline.runs()
        if not runs:
            raise HTTPException(status_code=409, detail="no pipeline runs yet")
        latest = runs[-1]
        return {"run_id": latest["run_id"], "batch": latest["batch"], "gate_reports": latest["gate_reports"]}

    @app.get("/pipeline/runs")
    def list_runs():
        return pipeline.runs()

    @app.post("/pipeline/run/{batch_name}")
    def run_batch(batch_name: str, x_role: str | None = Header(default=None)):
        role = _role(x_role)
        try:
            pipeline.catalog.require_publish(role)
        except AccessDenied as exc:
            denied(exc)
        if batch_name not in BATCHES:
            raise HTTPException(status_code=404, detail=f"unknown batch: {batch_name}")
        factory, day = BATCHES[batch_name]
        return pipeline.run(batch_name, factory(), day)

    @app.get("/triage")
    def triage():
        return pipeline.triage_items()

    # -- AI layer (extension) ------------------------------------------------
    @app.post("/ai/ask")
    def ai_ask(req: AskRequest):
        """Grounded QA over the published gold products. Abstains when
        no chunk clears the grounding threshold - see eval_ai/."""
        return ai_layer().ask(req.question)

    @app.get("/ai/index")
    def ai_index():
        layer = ai_layer()
        return {"chunks": len(layer.index), "products_indexed":
                sorted({c["metadata"]["product"] for c in layer.index.chunks})}

    @app.get("/ai/registry")
    def ai_registry():
        return AIRegistry().entries()

    # -- knowledge graph (extension) ------------------------------------------
    @app.get("/graph/stats")
    def graph_stats():
        return ai_layer().graph.stats()

    @app.get("/graph/feeders/{substation_id}")
    def graph_feeders(substation_id: str):
        graph = ai_layer().graph
        if substation_id not in graph.substation_feeders:
            raise HTTPException(status_code=404, detail=f"unknown substation: {substation_id}")
        return {"substation_id": substation_id,
                "feeders": graph.feeders_under_substation(substation_id)}

    @app.get("/graph/meters")
    def graph_meters(feeder: str | None = None, transformer: str | None = None,
                     substation: str | None = None):
        graph = ai_layer().graph
        try:
            if feeder:
                return {"feeder_id": feeder, "meters": graph.meters_under_feeder(feeder)}
            if transformer:
                return {"transformer_id": transformer,
                        "meters": graph.meters_under_transformer(transformer)}
            if substation:
                return {"substation_id": substation,
                        "meters": graph.meters_under_substation(substation)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown node: {exc}")
        raise HTTPException(status_code=400,
                            detail="pass one of: feeder, transformer, substation")

    @app.get("/graph/lineage/{meter_id}")
    def graph_lineage(meter_id: str):
        graph = ai_layer().graph
        if meter_id not in graph.meter:
            raise HTTPException(status_code=404, detail=f"unknown meter: {meter_id}")
        return {"meter_id": meter_id, "path": graph.lineage_path(meter_id)}

    @app.get("/graph/impact/quarantine")
    def graph_impact(x_role: str | None = Header(default=None)):
        role = _role(x_role)
        try:
            pipeline.catalog.require_read(role, "silver")
        except AccessDenied as exc:
            denied(exc)
        rows = pipeline.lakehouse.read("silver", "meter_readings_quarantine")
        return ai_layer().graph.impact_of_quarantine(rows)

    # -- customer lifecycle models (extension) ---------------------------
    @app.get("/lifecycle/models")
    def lifecycle_models():
        """The registered lifecycle models and the serving bundle."""
        from .lifecycle import serving as lc_serving
        from .lifecycle import tracking as lc_tracking

        summary = []
        if lc_tracking.SUMMARY_PATH.exists():
            summary = json.loads(lc_tracking.SUMMARY_PATH.read_text())
        return {"bundle": lc_serving.load_manifest(),
                "registry": summary}

    @app.post("/lifecycle/score")
    def lifecycle_score(req: LifecycleScoreRequest):
        """Batch-score customer feature rows with a bundled model."""
        from .lifecycle import serving as lc_serving

        try:
            scores = lc_serving.score(lc_serving.BUNDLE_DIR, req.model,
                                      req.customers)
        except KeyError:
            raise HTTPException(status_code=404,
                                detail=f"unknown model: {req.model}")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        return {"model": req.model, "scored": len(scores), "scores": scores}

    @app.get("/lifecycle/monitoring")
    def lifecycle_monitoring():
        """The committed drift report for the lifecycle models."""
        from .lifecycle import serving as lc_serving

        path = lc_serving.MONITORING_DIR / "report.json"
        if not path.exists():
            raise HTTPException(status_code=409,
                                detail="monitoring report not built yet")
        return json.loads(path.read_text())

    # -- SPO analytics layer (extension 3) -------------------------------
    @app.get("/spo/models")
    def spo_models():
        """The SPO registry state and the promoted serving bundle."""
        from .spo import serving as spo_serving

        try:
            manifest = spo_serving.load_manifest()
        except FileNotFoundError:
            raise HTTPException(status_code=409,
                                detail="SPO layer not built yet")
        reg_path = spo_serving.ROOT / "spo_data" / "registry.json"
        registry = (json.loads(reg_path.read_text())
                    if reg_path.exists() else {})
        return {"bundle": manifest, "registry": registry}

    @app.post("/spo/forecast")
    def spo_forecast(req: SpoForecastRequest):
        """Day-ahead hourly forecast from the promoted forecast model."""
        from .spo import serving as spo_serving

        try:
            return spo_serving.forecast(spo_serving.BUNDLE_DIR,
                                        req.feeder_id, req.date)
        except FileNotFoundError:
            raise HTTPException(status_code=409,
                                detail="SPO layer not built yet")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.get("/spo/risk")
    def spo_risk():
        """Promoted risk model metrics + highest-risk transformers."""
        from .spo import serving as spo_serving

        path = spo_serving.ROOT / "spo_data" / "summary.json"
        if not path.exists():
            raise HTTPException(status_code=409,
                                detail="SPO layer not built yet")
        summary = json.loads(path.read_text())
        return {"model": summary["report"]["risk"],
                "selection": summary["risk"]["selection"]}

    @app.get("/spo/stream")
    def spo_stream():
        """Simulated-stream ingestion outcome from the build run."""
        from .spo import serving as spo_serving

        path = spo_serving.ROOT / "spo_data" / "summary.json"
        if not path.exists():
            raise HTTPException(status_code=409,
                                detail="SPO layer not built yet")
        return json.loads(path.read_text())["stream"]

    @app.get("/spo/report")
    def spo_report():
        """The automated SPO report pack, incl. ranked interventions."""
        from .spo import serving as spo_serving

        path = spo_serving.ROOT / "spo_data" / "report.json"
        if not path.exists():
            raise HTTPException(status_code=409,
                                detail="SPO layer not built yet")
        return json.loads(path.read_text())

    @app.post("/triage/{triage_id}/approve")
    def approve(triage_id: str, x_role: str | None = Header(default=None)):
        role = _role(x_role)
        try:
            return pipeline.approve_remediation(triage_id, role)
        except AccessDenied as exc:
            denied(exc)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown triage item: {triage_id}")

    return app


app = create_app()
