"""Deterministic synthetic source data for the grid data-products platform.

Everything here is synthetic and labelled as such. The data models a small
utility distribution network shaped like Southern Company's published
Grid Hierarchy Data Product (transformer -> substation -> feeder ->
secondary service), plus AMI meter interval readings and outage events.

Two ingestion batches exist:

* ``batch_clean``  - a well-formed day of source data.
* ``batch_defect`` - a second day carrying planted data-quality defects
  (duplicates, nulls, range violations, orphan meters, late records) so
  the silver-layer quarantine and the quality gates have real failures
  to catch. Every planted defect is counted in ``DEFECT_MANIFEST`` so
  tests can assert the pipeline catches exactly what was planted.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta, timezone

SEED = 42
BASE_TIME = datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc)

# Planted defects in batch_defect, by quarantine reason. Tests assert the
# pipeline reports exactly these counts.
DEFECT_MANIFEST = {
    "duplicate": 12,
    "null_value": 9,
    "range_violation": 7,
    "orphan_record": 6,
    "late_arrival": 5,
}
DEFECT_TOTAL = sum(DEFECT_MANIFEST.values())


def _rng(tag: str) -> random.Random:
    return random.Random(f"{SEED}:{tag}")


def grid_hierarchy() -> list[dict]:
    """Asset hierarchy rows: substation -> feeder -> transformer -> meter."""
    rows: list[dict] = []
    for s in range(1, 4):
        substation = f"SUB-{s:02d}"
        for f in range(1, 4):
            feeder = f"{substation}-F{f}"
            for t in range(1, 5):
                transformer = f"{feeder}-T{t}"
                for m in range(1, 7):
                    meter = f"{transformer}-M{m}"
                    rows.append(
                        {
                            "meter_id": meter,
                            "transformer_id": transformer,
                            "feeder_id": feeder,
                            "substation_id": substation,
                            "service_type": "residential" if m <= 4 else "commercial",
                            "phase": ["A", "B", "C"][(t + m) % 3],
                        }
                    )
    return rows


def meter_ids() -> list[str]:
    return [r["meter_id"] for r in grid_hierarchy()]


def _day_readings(day_offset: int, tag: str) -> list[dict]:
    """Hourly AMI readings for every meter for one day (24 intervals)."""
    rng = _rng(tag)
    start = BASE_TIME + timedelta(days=day_offset)
    rows: list[dict] = []
    for meter in meter_ids():
        digest = int(hashlib.md5(meter.encode()).hexdigest()[:4], 16)
        base = 0.4 + (digest % 100) / 250.0
        for h in range(24):
            ts = start + timedelta(hours=h)
            # Morning and evening peaks, like a residential load curve.
            peak = 1.0 + 0.9 * (h in (7, 8, 18, 19, 20)) + 0.3 * (h in (12, 13))
            kwh = round(base * peak * rng.uniform(0.75, 1.25), 4)
            rows.append(
                {
                    "meter_id": meter,
                    "interval_start": ts.isoformat(),
                    "kwh": kwh,
                    "source_system": "AMI_HEAD_END",
                }
            )
    return rows


def outage_events() -> list[dict]:
    rng = _rng("outages")
    hierarchy = grid_hierarchy()
    feeders = sorted({r["feeder_id"] for r in hierarchy})
    meters_by_feeder: dict[str, int] = {}
    for r in hierarchy:
        meters_by_feeder[r["feeder_id"]] = meters_by_feeder.get(r["feeder_id"], 0) + 1
    events: list[dict] = []
    for i in range(18):
        feeder = feeders[rng.randrange(len(feeders))]
        start = BASE_TIME + timedelta(hours=rng.randrange(0, 60))
        duration_min = rng.choice([12, 25, 40, 65, 90, 130, 180])
        events.append(
            {
                "event_id": f"OUT-{i + 1:03d}",
                "feeder_id": feeder,
                "started_at": start.isoformat(),
                "restored_at": (start + timedelta(minutes=duration_min)).isoformat(),
                "customers_interrupted": rng.randrange(5, meters_by_feeder[feeder] + 1),
                "cause_code": rng.choice(["TREE", "LIGHTNING", "EQUIPMENT", "VEHICLE", "ANIMAL"]),
            }
        )
    return events


def batch_clean() -> dict[str, list[dict]]:
    return {
        "grid_hierarchy": grid_hierarchy(),
        "meter_readings": _day_readings(0, "clean"),
        "outage_events": outage_events(),
    }


def batch_defect() -> dict[str, list[dict]]:
    """Day-2 readings with planted defects; hierarchy/outages unchanged.

    Defect sets are sampled disjointly from the pristine base rows so the
    quarantine histogram always matches DEFECT_MANIFEST exactly.
    """
    rows = _day_readings(1, "defect")
    base_len = len(rows)
    rng = _rng("plant")

    base_idx = list(range(base_len))
    rng.shuffle(base_idx)
    null_idx = set(base_idx[: DEFECT_MANIFEST["null_value"]])
    range_idx = set(base_idx[DEFECT_MANIFEST["null_value"]: DEFECT_MANIFEST["null_value"] + DEFECT_MANIFEST["range_violation"]])
    dup_idx = base_idx[DEFECT_MANIFEST["null_value"] + DEFECT_MANIFEST["range_violation"]:
                       DEFECT_MANIFEST["null_value"] + DEFECT_MANIFEST["range_violation"] + DEFECT_MANIFEST["duplicate"]]

    for i in null_idx:
        rows[i]["kwh"] = None
    for i in range_idx:
        rows[i]["kwh"] = -abs(rows[i]["kwh"]) - 0.5
    for i in dup_idx:
        rows.append(dict(rows[i]))
    # Orphan records: meters that do not exist in the hierarchy.
    start = BASE_TIME + timedelta(days=1)
    for i in range(DEFECT_MANIFEST["orphan_record"]):
        rows.append(
            {
                "meter_id": f"GHOST-{i + 1:03d}",
                "interval_start": (start + timedelta(hours=i)).isoformat(),
                "kwh": 1.25,
                "source_system": "AMI_HEAD_END",
            }
        )
    # Late arrivals: day-0 timestamps delivered in the day-2 batch.
    for row in rng.sample(_day_readings(0, "clean"), DEFECT_MANIFEST["late_arrival"]):
        rows.append(dict(row))

    rng.shuffle(rows)
    return {
        "grid_hierarchy": grid_hierarchy(),
        "meter_readings": rows,
        "outage_events": outage_events(),
    }


def fingerprint(rows: list[dict]) -> str:
    blob = json.dumps(rows, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
