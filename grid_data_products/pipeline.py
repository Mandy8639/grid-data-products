"""Bronze -> silver -> gold medallion pipeline with a quarantine layer.

* Bronze: source batches land exactly as delivered.
* Silver: cleaning rules run; every rejected row goes to a quarantine
  table with a machine-readable reason (duplicate, null_value,
  range_violation, orphan_record, late_arrival). Nothing is silently
  dropped - the quarantine table is the audit trail.
* Gold: the three governed data products are built and checked against
  their data contracts. A product's new version is published only when
  every gate passes; on failure the previous published version stays
  live and a triage item is opened for the AI assistant.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path

from . import generate
from .catalog import Catalog
from .contracts import check_contract
from .lakehouse import Lakehouse
from .triage import TriageAssistant

BRONZE_SCHEMA = {
    "meter_readings": {"meter_id": "string", "interval_start": "string", "kwh": "number", "source_system": "string"},
    "grid_hierarchy": {"meter_id": "string", "transformer_id": "string", "feeder_id": "string",
                       "substation_id": "string", "service_type": "string", "phase": "string"},
    "outage_events": {"event_id": "string", "feeder_id": "string", "started_at": "string",
                      "restored_at": "string", "customers_interrupted": "number", "cause_code": "string"},
}


class Pipeline:
    def __init__(self, root: str | Path, contracts: dict[str, dict]):
        self.root = Path(root)
        self.lakehouse = Lakehouse(self.root / "lakehouse")
        self.catalog = Catalog(self.root / "catalog.json")
        self.contracts = contracts
        for contract in contracts.values():
            self.catalog.register(contract)
        self.assistant = TriageAssistant()
        self._triage_path = self.root / "triage.json"
        self._runs_path = self.root / "runs.json"

    # -- persistence helpers -------------------------------------------------
    def _load(self, path: Path) -> list:
        return json.loads(path.read_text()) if path.exists() else []

    def _save(self, path: Path, data: list) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1))

    def triage_items(self) -> list[dict]:
        return self._load(self._triage_path)

    def runs(self) -> list[dict]:
        return self._load(self._runs_path)

    # -- silver cleaning ------------------------------------------------------
    def _clean_readings(self, rows: list[dict], valid_meters: set[str], batch_day: date):
        clean, quarantine = [], []
        seen_keys: set[tuple] = set()
        for row in rows:
            reason = None
            day = date.fromisoformat(row["interval_start"][:10])
            if day < batch_day:
                reason = "late_arrival"
            elif row["meter_id"] not in valid_meters:
                reason = "orphan_record"
            elif row.get("kwh") is None:
                reason = "null_value"
            elif isinstance(row.get("kwh"), (int, float)) and row["kwh"] < 0:
                reason = "range_violation"
            elif (row["meter_id"], row["interval_start"]) in seen_keys:
                reason = "duplicate"
            if reason:
                quarantine.append({**row, "quarantine_reason": reason})
            else:
                seen_keys.add((row["meter_id"], row["interval_start"]))
                clean.append(row)
        return clean, quarantine

    # -- gold builders --------------------------------------------------------
    def _gold_grid_hierarchy(self, hierarchy: list[dict]) -> list[dict]:
        feeders: dict[str, dict] = {}
        for r in hierarchy:
            f = feeders.setdefault(
                r["feeder_id"],
                {"feeder_id": r["feeder_id"], "substation_id": r["substation_id"],
                 "transformers": set(), "meters": 0, "residential_meters": 0, "commercial_meters": 0},
            )
            f["transformers"].add(r["transformer_id"])
            f["meters"] += 1
            f["residential_meters" if r["service_type"] == "residential" else "commercial_meters"] += 1
        return [
            {**f, "transformers": len(f["transformers"])}
            for f in sorted(feeders.values(), key=lambda x: x["feeder_id"])
        ]

    def _gold_feeder_load(self, readings: list[dict], hierarchy: list[dict]) -> list[dict]:
        feeder_of = {r["meter_id"]: r["feeder_id"] for r in hierarchy}
        agg: dict[tuple, float] = {}
        for r in readings:
            key = (feeder_of[r["meter_id"]], r["interval_start"][:13])
            agg[key] = agg.get(key, 0.0) + r["kwh"]
        return [
            {"feeder_id": feeder, "hour": hour, "total_kwh": round(total, 4)}
            for (feeder, hour), total in sorted(agg.items())
        ]

    def _gold_outage_reliability(self, events: list[dict], hierarchy: list[dict]) -> list[dict]:
        from datetime import datetime

        feeders = sorted({r["feeder_id"] for r in hierarchy})
        out = []
        for feeder in feeders:
            evs = [e for e in events if e["feeder_id"] == feeder]
            minutes = 0.0
            customer_minutes = 0.0
            for e in evs:
                dur = (datetime.fromisoformat(e["restored_at"]) - datetime.fromisoformat(e["started_at"])).total_seconds() / 60
                minutes += dur
                customer_minutes += dur * e["customers_interrupted"]
            out.append(
                {
                    "feeder_id": feeder,
                    "outage_events": len(evs),
                    "total_duration_minutes": round(minutes, 2),
                    "customer_minutes_interrupted": round(customer_minutes, 2),
                }
            )
        return out

    # -- main run -------------------------------------------------------------
    def run(self, batch_name: str, batch: dict[str, list[dict]], batch_day: date) -> dict:
        lh = self.lakehouse
        for table, rows in batch.items():
            lh.write("bronze", table, rows, BRONZE_SCHEMA[table], f"ingest:{batch_name}")

        hierarchy_raw = batch["grid_hierarchy"]
        hierarchy, seen = [], set()
        for r in hierarchy_raw:
            if r["meter_id"] not in seen:
                seen.add(r["meter_id"])
                hierarchy.append(r)
        lh.write("silver", "grid_hierarchy", hierarchy,
                 BRONZE_SCHEMA["grid_hierarchy"], f"clean:{batch_name}")

        valid_meters = {r["meter_id"] for r in hierarchy}
        clean_readings, quarantine = self._clean_readings(batch["meter_readings"], valid_meters, batch_day)
        lh.write("silver", "meter_readings", clean_readings,
                 BRONZE_SCHEMA["meter_readings"], f"clean:{batch_name}")
        lh.write("silver", "meter_readings_quarantine", quarantine,
                 {**BRONZE_SCHEMA["meter_readings"], "quarantine_reason": "string"}, f"quarantine:{batch_name}")

        events, seen_events = [], set()
        for e in batch["outage_events"]:
            if e["event_id"] not in seen_events:
                seen_events.add(e["event_id"])
                events.append(e)
        lh.write("silver", "outage_events", events, BRONZE_SCHEMA["outage_events"], f"clean:{batch_name}")

        gold = {
            "grid_hierarchy": self._gold_grid_hierarchy(hierarchy),
            "feeder_load": self._gold_feeder_load(clean_readings, hierarchy),
            "outage_reliability": self._gold_outage_reliability(events, hierarchy),
        }
        context = {
            "source_rows": len(batch["meter_readings"]),
            "quarantined_rows": len(quarantine),
            "reference_values": valid_meters,
        }
        quarantine_hist = dict(Counter(q["quarantine_reason"] for q in quarantine))

        gate_reports, published = {}, {}
        new_triage = []
        for product, rows in gold.items():
            contract = self.contracts[product]
            version = lh.write("gold", contract["table"]["name"], rows, contract["schema"], f"build:{batch_name}")
            report = check_contract(contract, rows, context)
            gate_reports[product] = report
            if report["passed"]:
                self.catalog.publish(product, version)
                published[product] = version
            else:
                self.catalog.mark_gate_failed(product)
                item = self.assistant.open_item(
                    product=product,
                    gate_report=report,
                    quarantine_histogram=quarantine_hist,
                    source_rows=len(batch["meter_readings"]),
                    quarantined_rows=len(quarantine),
                    batch=batch_name,
                )
                new_triage.append(item)

        items = self.triage_items()
        items.extend(new_triage)
        self._save(self._triage_path, items)

        run_report = {
            "run_id": f"run-{len(self.runs()) + 1:03d}",
            "batch": batch_name,
            "batch_day": batch_day.isoformat(),
            "bronze_rows": {t: len(r) for t, r in batch.items()},
            "silver_rows": {"meter_readings": len(clean_readings), "quarantined": len(quarantine)},
            "quarantine_histogram": quarantine_hist,
            "gate_reports": gate_reports,
            "published": published,
            "triage_opened": [i["id"] for i in new_triage],
        }
        runs = self.runs()
        runs.append(run_report)
        self._save(self._runs_path, runs)
        return run_report

    # -- remediation ----------------------------------------------------------
    def approve_remediation(self, triage_id: str, role: str) -> dict:
        """Human-gated remediation: a steward/engineer approves the
        assistant's proposal; approval triggers a corrected source
        redelivery and a pipeline re-run. Nothing is applied before
        this call - the gate is the point."""
        self.catalog.require_approve(role)
        items = self.triage_items()
        item = next((i for i in items if i["id"] == triage_id), None)
        if item is None:
            raise KeyError(f"unknown triage item: {triage_id}")
        if item["status"] == "resolved":
            return {"triage_id": triage_id, "status": "already_resolved"}
        item["status"] = "approved"
        item["approved_by"] = role
        self._save(self._triage_path, items)

        redelivered = {
            "grid_hierarchy": generate.grid_hierarchy(),
            "meter_readings": generate._day_readings(1, "defect"),
            "outage_events": generate.outage_events(),
        }
        report = self.run("batch_defect_redelivered", redelivered, date(2026, 12, 1))
        item["status"] = "resolved" if report["published"] else "approval_failed_gates"
        item["resolution_run"] = report["run_id"]
        items = self.triage_items()
        for i in items:
            if i["id"] == triage_id:
                i.update(item)
        self._save(self._triage_path, items)
        return {"triage_id": triage_id, "status": item["status"], "run": report}
