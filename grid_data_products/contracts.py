"""Data contracts and quality gates for published data products.

A data product is only *published* (visible in the catalog at a new
version) when every quality gate in its contract passes. A failed gate
quarantines the new version: consumers keep reading the last published
version, and the failure becomes a triage item for the AI assistant.

Contract shape (JSON, see ``contracts/``)::

    {
      "product": "feeder_load",
      "owner": "data-products-team",
      "description": "...",
      "table": {"layer": "gold", "name": "feeder_load"},
      "schema": {"feeder_id": "string", "kwh": "number", ...},
      "gates": [
        {"type": "completeness", "column": "kwh", "min_rate": 0.99},
        {"type": "uniqueness", "columns": ["feeder_id", "hour"]},
        {"type": "range", "column": "kwh", "min": 0},
        {"type": "quarantine_rate", "max_rate": 0.02},
        {"type": "row_count", "min_rows": 100}
      ]
    }
"""

from __future__ import annotations

import json
from pathlib import Path


def load_contract(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def load_contracts(directory: str | Path) -> dict[str, dict]:
    contracts = {}
    for path in sorted(Path(directory).glob("*.json")):
        contract = load_contract(path)
        contracts[contract["product"]] = contract
    return contracts


def _rate(numerator: int, denominator: int) -> float:
    return (numerator / denominator) if denominator else 1.0


def check_gate(gate: dict, rows: list[dict], context: dict) -> dict:
    """Evaluate one gate. Returns {type, passed, detail, metrics}."""
    kind = gate["type"]
    result: dict = {"type": kind, "gate": gate}
    if kind == "completeness":
        col = gate["column"]
        present = sum(1 for r in rows if r.get(col) is not None)
        rate = _rate(present, len(rows))
        result.update(passed=rate >= gate["min_rate"], detail=f"{col} completeness {rate:.4f} >= {gate['min_rate']}",
                      metrics={"rate": round(rate, 4)})
    elif kind == "uniqueness":
        cols = gate["columns"]
        seen = [tuple(r.get(c) for c in cols) for r in rows]
        dupes = len(seen) - len(set(seen))
        result.update(passed=dupes == 0, detail=f"{dupes} duplicate keys on {cols}",
                      metrics={"duplicates": dupes})
    elif kind == "range":
        col = gate["column"]
        bad = sum(1 for r in rows if isinstance(r.get(col), (int, float)) and r[col] < gate["min"])
        result.update(passed=bad == 0, detail=f"{bad} rows below min {gate['min']} on {col}",
                      metrics={"violations": bad})
    elif kind == "quarantine_rate":
        total = context.get("source_rows", 0)
        quarantined = context.get("quarantined_rows", 0)
        rate = _rate(quarantined, total)
        result.update(passed=rate <= gate["max_rate"],
                      detail=f"quarantine rate {rate:.4f} <= {gate['max_rate']}",
                      metrics={"rate": round(rate, 4), "quarantined": quarantined, "source_rows": total})
    elif kind == "row_count":
        result.update(passed=len(rows) >= gate["min_rows"],
                      detail=f"{len(rows)} rows >= {gate['min_rows']}",
                      metrics={"rows": len(rows)})
    elif kind == "referential":
        col, ref = gate["column"], set(context.get("reference_values", []))
        orphans = sum(1 for r in rows if r.get(col) not in ref)
        result.update(passed=orphans == 0, detail=f"{orphans} orphan values on {col}",
                      metrics={"orphans": orphans})
    else:
        raise ValueError(f"unknown gate type: {kind}")
    return result


def check_contract(contract: dict, rows: list[dict], context: dict) -> dict:
    """Evaluate every gate in a contract. Returns a gate report."""
    results = [check_gate(g, rows, context) for g in contract["gates"]]
    return {
        "product": contract["product"],
        "passed": all(r["passed"] for r in results),
        "gates": results,
    }
