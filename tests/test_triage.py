import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grid_data_products.triage import PLAYBOOK, TriageAssistant

assistant = TriageAssistant()


def classify(**ctx):
    base = {"product": "feeder_load", "quarantine_histogram": {}, "schema_errors": 0,
            "freshness_lag_hours": 0, "freshness_sla_hours": 24}
    base.update(ctx)
    return assistant.classify(base)


def test_duplicate_surge():
    v = classify(quarantine_histogram={"duplicate": 30, "null_value": 4})
    assert v["classification"] == "DUPLICATE_SURGE"
    assert v["action"] == PLAYBOOK["DUPLICATE_SURGE"]["action"]


def test_null_spike():
    v = classify(quarantine_histogram={"null_value": 20, "duplicate": 5})
    assert v["classification"] == "NULL_SPIKE"


def test_range_violation():
    v = classify(quarantine_histogram={"range_violation": 17, "duplicate": 3})
    assert v["classification"] == "RANGE_VIOLATION"


def test_orphan_records():
    v = classify(quarantine_histogram={"orphan_record": 13, "late_arrival": 2})
    assert v["classification"] == "ORPHAN_RECORDS"


def test_late_data():
    v = classify(quarantine_histogram={"late_arrival": 22, "null_value": 4})
    assert v["classification"] == "LATE_DATA"


def test_schema_drift_takes_precedence():
    v = classify(quarantine_histogram={"duplicate": 50}, schema_errors=2)
    assert v["classification"] == "SCHEMA_DRIFT"


def test_freshness_breach():
    v = classify(freshness_lag_hours=40)
    assert v["classification"] == "FRESHNESS_BREACH"


def test_mixed_when_no_dominant_reason():
    v = classify(quarantine_histogram={"duplicate": 10, "null_value": 9, "orphan_record": 8})
    assert v["classification"] == "MIXED_QUALITY_REGRESSION"


def test_every_verdict_requires_human_approval():
    for hist in [{"duplicate": 5}, {"null_value": 5}, {}]:
        assert classify(quarantine_histogram=hist)["requires_human_approval"] is True


def test_frozen_eval_file_passes():
    import json
    import subprocess

    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run([sys.executable, "-m", "eval.run_eval"], cwd=root,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "40/40" in proc.stdout
