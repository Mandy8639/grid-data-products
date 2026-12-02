"""FastAPI service over the data-products platform.

Access is role-based, mirroring Unity Catalog grants. Callers pass a
role in the ``X-Role`` header: ``data_engineer``, ``data_steward``,
``analyst`` or ``business_user`` (default). Analysts and business users
can read published gold products only; bronze/silver and the quarantine
audit trail are restricted to engineers and stewards.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query

from . import generate
from .catalog import AccessDenied
from .contracts import load_contracts
from .pipeline import Pipeline

CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "contracts"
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

    app = FastAPI(title="Grid Data Products Platform", version="1.0.0")
    app.state.pipeline = pipeline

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
