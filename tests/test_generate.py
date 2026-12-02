import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from grid_data_products import generate


def test_hierarchy_shape():
    rows = generate.grid_hierarchy()
    assert len(rows) == 216  # 3 substations x 3 feeders x 4 transformers x 6 meters
    assert len({r["feeder_id"] for r in rows}) == 9
    assert len({r["meter_id"] for r in rows}) == 216


def test_generation_is_deterministic():
    a, b = generate.batch_clean(), generate.batch_clean()
    assert generate.fingerprint(a["meter_readings"]) == generate.fingerprint(b["meter_readings"])
    assert generate.fingerprint(a["outage_events"]) == generate.fingerprint(b["outage_events"])


def test_clean_batch_has_no_defects():
    rows = generate.batch_clean()["meter_readings"]
    assert len(rows) == 216 * 24
    assert all(r["kwh"] is not None and r["kwh"] >= 0 for r in rows)
    keys = [(r["meter_id"], r["interval_start"]) for r in rows]
    assert len(keys) == len(set(keys))
    valid = set(generate.meter_ids())
    assert all(r["meter_id"] in valid for r in rows)


def test_defect_batch_size():
    rows = generate.batch_defect()["meter_readings"]
    expected = 216 * 24 + generate.DEFECT_MANIFEST["duplicate"] + generate.DEFECT_MANIFEST["orphan_record"] + generate.DEFECT_MANIFEST["late_arrival"]
    assert len(rows) == expected


def test_defect_batch_contains_each_planted_class():
    rows = generate.batch_defect()["meter_readings"]
    valid = set(generate.meter_ids())
    assert sum(1 for r in rows if r["kwh"] is None) == generate.DEFECT_MANIFEST["null_value"]
    assert sum(1 for r in rows if isinstance(r["kwh"], (int, float)) and r["kwh"] < 0) == generate.DEFECT_MANIFEST["range_violation"]
    assert sum(1 for r in rows if r["meter_id"] not in valid) == generate.DEFECT_MANIFEST["orphan_record"]
    assert sum(1 for r in rows if r["interval_start"].startswith("2026-11-30")) == generate.DEFECT_MANIFEST["late_arrival"]
