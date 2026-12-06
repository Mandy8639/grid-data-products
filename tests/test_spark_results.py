import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESULTS = Path(__file__).resolve().parent.parent / "spark" / "results.json"


def _results():
    return json.loads(RESULTS.read_text())


def test_spark_run_reconciled_with_local_engine():
    d = _results()
    assert d["reconciled"] is True
    for batch, rec in d["reconciliation"].items():
        assert rec["clean_rows_match"] is True, batch
        assert rec["feeder_load"]["mismatches"] == [], batch
        assert rec["grid_hierarchy"]["mismatches"] == [], batch
        assert rec["outage_reliability"]["mismatches"] == [], batch
        assert rec["quarantine"]["reconciles"] is True, batch


def test_spark_defect_batch_counts():
    d = _results()
    silver = d["batches"]["batch_defect"]["stages"]["silver_clean"]
    assert silver["input_rows"] == 5207
    assert silver["output_rows"] == 5168
    assert silver["duplicate"] == 12 and silver["null_value"] == 9
    assert silver["range_violation"] == 7 and silver["orphan_record"] == 6
    # The notebook's batch-day filter excludes the 5 late arrivals upstream.
    assert silver["excluded_by_batch_day_filter"] == 5
    assert silver["quarantine_rows"] == 34


def test_spark_results_are_honest_about_environment():
    d = _results()
    assert d["environment"]["master"] == "local[2]"
    assert "NOT a Databricks" in d["environment"]["note"]
