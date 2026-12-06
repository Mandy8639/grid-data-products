"""Tests for the Customer Lifecycle Models layer.

Unit-level checks on the deterministic pieces (dataset, statistics)
plus the committed artifacts (hash lock, serving bundle, monitoring
report, Spark ML reconciliation) and the API surface. The full
end-to-end behavioural contract lives in the frozen eval
(``eval_lifecycle/``); these tests keep the pieces honest in the
ordinary pytest run.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from grid_data_products.api import create_app
from grid_data_products.lifecycle import dataset as ds
from grid_data_products.lifecycle import serving, stats

ROOT = Path(__file__).resolve().parent.parent


def test_dataset_regeneration_is_byte_identical():
    rows_a = ds.generate_rows()
    rows_b = ds.generate_rows()
    assert ds.to_jsonl(rows_a) == ds.to_jsonl(rows_b)
    assert ds.sha256_of(rows_a) == ds.LOCK_PATH.read_text().strip()


def test_dataset_shape_and_splits():
    rows = ds.load_rows()
    assert len(rows) == 6000
    assert ds.check_lock()
    sizes = {}
    for r in rows:
        sizes[r["split"]] = sizes.get(r["split"], 0) + 1
    assert sizes == {"train": 3600, "validation": 1200, "holdout": 1200}
    assert all(set(ds.SCHEMA) <= set(r) for r in rows[:50])


def test_stats_known_values():
    # Textbook check: equal rates -> diff 0, p 1, h 0.
    out = stats.analyze_binary((50, 100), (50, 100))
    assert out["effect"]["diff"] == 0.0
    assert out["test"]["p_value"] == 1.0
    assert out["effect"]["cohens_h"] == 0.0
    assert out["test"]["significant"] is False
    # A plainly real effect at decent n is significant, CI excludes 0.
    out = stats.analyze_binary((700, 1000), (800, 1000))
    assert out["test"]["significant"] is True
    assert out["effect"]["ci_diff"][0] > 0
    assert stats.required_sample_size(1570 / 2100, 0.04) == 1749


def test_serving_bundle_scores_and_contract():
    rows = ds.load_rows()
    sample = [r for r in rows if r["split"] == "holdout"][:3]
    out = serving.score(serving.BUNDLE_DIR, "churned", sample)
    assert len(out) == 3
    for entry in out:
        assert 0.0 <= entry["probability"] <= 1.0
        assert entry["bundle_version"] == "1"
    manifest = serving.load_manifest()
    assert set(manifest["models"]) == {"churned", "upgrade"}
    with pytest.raises(ValueError):
        serving.score(serving.BUNDLE_DIR, "churned",
                      [{"customer_id": "X"}])  # missing features
    with pytest.raises(KeyError):
        serving.score(serving.BUNDLE_DIR, "nope", sample)


def test_monitoring_report_flags_planted_drift():
    report = json.loads(
        (ROOT / "lifecycle_data" / "monitoring" / "report.json").read_text())
    assert "arrears_count_12m" in report["materially_drifted"]
    assert "price_per_kwh" in report["materially_drifted"]
    top = max(report["features"],
              key=lambda f: report["features"][f]["psi"])
    assert top == "arrears_count_12m"
    assert report["score_psi"] > 0.25


def test_spark_lifecycle_results_reconcile():
    spark = json.loads((ROOT / "spark" / "lifecycle_results.json").read_text())
    results = json.loads((ROOT / "lifecycle_data" / "results.json").read_text())
    assert "NOT a managed cloud workspace run" in spark["environment"]["note"]
    assert spark["dataset"]["splits"]["train"]["rows"] == 3600
    ref = results["reference_defaults_holdout_roc_auc"]
    for target in ("churned", "upgrade"):
        s = spark["targets"][target]["logistic_regression"]["holdout_roc_auc"]
        k = ref[target]["logistic_regression_default"]
        assert abs(s - k) <= 0.03, target


def test_registry_summary_committed():
    summary = json.loads(
        (ROOT / "lifecycle_data" / "registry_summary.json").read_text())
    by_name = {e["name"]: e for e in summary}
    assert set(by_name) == {"lifecycle-churn-model",
                            "lifecycle-propensity-model"}
    for entry in summary:
        assert entry["version"] == "1"
        assert entry["status"] == "READY"
        assert "holdout_roc_auc" in entry["metrics"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("api_lifecycle")
    return TestClient(create_app(root=str(root), bootstrap=False))


def test_lifecycle_api(client):
    r = client.get("/lifecycle/models")
    assert r.status_code == 200
    body = r.json()
    assert body["bundle"]["bundle_version"] == "1"
    assert len(body["registry"]) == 2

    rows = ds.load_rows()
    sample = [{f: row[f] for f in serving.ALL_FEATURES}
              | {"customer_id": row["customer_id"]}
              for row in rows[:2]]
    r = client.post("/lifecycle/score",
                    json={"model": "churned", "customers": sample})
    assert r.status_code == 200
    assert r.json()["scored"] == 2

    r = client.post("/lifecycle/score",
                    json={"model": "nope", "customers": sample})
    assert r.status_code == 404
    r = client.post("/lifecycle/score",
                    json={"model": "churned",
                          "customers": [{"customer_id": "X"}]})
    assert r.status_code == 422

    r = client.get("/lifecycle/monitoring")
    assert r.status_code == 200
    assert "arrears_count_12m" in r.json()["materially_drifted"]
