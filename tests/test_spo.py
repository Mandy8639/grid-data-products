"""Tests for the SPO analytics layer (grid_data_products/spo).

The build fixture runs the full deterministic build once into a
throwaway directory; API tests read the committed spo_data/
artifacts, like the lifecycle API tests read lifecycle_data/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from grid_data_products.api import create_app
from grid_data_products.spo import data as spo_data
from grid_data_products.spo import registry as spo_registry
from grid_data_products.spo import streaming
from grid_data_products.spo.build import run_build


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("spo")
    return run_build(out), out


# -- data --------------------------------------------------------------------

def test_load_series_shape_and_split():
    rows = spo_data.load_series()
    assert len(rows) == 9 * 60 * 24
    assert sum(r["split"] == "train" for r in rows) == 9 * 42 * 24
    assert sum(r["split"] == "holdout" for r in rows) == 9 * 18 * 24


def test_data_deterministic():
    assert spo_data.fingerprint(spo_data.load_series()) == \
        spo_data.fingerprint(spo_data.load_series())
    insp_a = spo_data.transformer_inspections()
    insp_b = spo_data.transformer_inspections()
    assert spo_data.fingerprint(insp_a) == spo_data.fingerprint(insp_b)
    assert len(insp_a) == 36 * spo_data.SNAPSHOTS_PER_TRANSFORMER


def test_forecast_features_are_origin_safe():
    from grid_data_products.spo import models
    feat = models.build_forecast_features(spo_data.load_series())
    # targets start at day 28 (28 days of history) and cover both splits
    assert feat["day_index"].min() == 28
    assert set(feat["split"]) == {"train", "holdout"}
    row = feat[(feat["feeder_id"] == "SUB-01-F1") & (feat["day_index"] == 40)
               & (feat["hour"] == 7)].iloc[0]
    series = {(r["day_index"], r["hour"]): r["load_kw"]
              for r in spo_data.load_series() if r["feeder_id"] == "SUB-01-F1"}
    assert row["lag_1d"] == series[(39, 7)]
    assert row["lag_7d"] == series[(33, 7)]


# -- registry gate -------------------------------------------------------------

def test_gate_promotes_and_refuses():
    fc_base = {"seasonal_naive": {"mape": 0.05}}
    good = spo_registry.gate_checks("forecast", {"mape": 0.03}, fc_base)
    assert all(c["passed"] for c in good)
    bad = spo_registry.gate_checks("forecast", {"mape": 0.049}, fc_base)
    assert not all(c["passed"] for c in bad)  # improvement only 2%
    risk_base = {"age_only_baseline": {"roc_auc": 0.75}}
    bad_risk = spo_registry.gate_checks("risk", {"roc_auc": 0.76}, risk_base)
    assert not all(c["passed"] for c in bad_risk)  # margin only 0.01


def test_build_gate_decisions(built):
    summary, _ = built
    assert summary["forecast"]["gate"]["decision"] == "promoted"
    assert summary["risk"]["gate"]["decision"] == "promoted"
    assert summary["forecast"]["degraded_gate"]["decision"] == "rejected"
    assert summary["risk"]["degraded_gate"]["decision"] == "rejected"
    assert summary["forecast"]["degraded_gate"]["rejection_reasons"]
    assert summary["risk"]["degraded_gate"]["rejection_reasons"]


# -- streaming -------------------------------------------------------------------

def test_stream_exactly_once_and_restatement():
    delivery, manifest = spo_data.stream_delivery()
    proc = streaming.run_delivery(delivery, manifest)
    assert proc.received == manifest["total_deliveries"]
    assert proc.accepted == manifest["base_events"]
    assert proc.duplicates == manifest["duplicate_deliveries"]
    assert len(proc.restatements) == manifest["late_events"]
    reference = streaming.reference_aggregates(spo_data.base_stream_events())
    assert set(proc.aggregates) == set(reference)
    for key, agg in reference.items():
        assert proc.aggregates[key]["readings"] == agg["readings"]
        assert abs(proc.aggregates[key]["kwh"] - agg["kwh"]) <= 0.01


# -- reporting -------------------------------------------------------------------

def test_ranked_list_rule(built):
    summary, _ = built
    ranked = summary["report"]["interventions"]
    assert [r["rank"] for r in ranked] == list(range(1, 10))
    scores = [r["score"] for r in ranked]
    assert scores == sorted(scores, reverse=True)
    for r in ranked:
        expected = 0.5 * r["growth_norm"] + 0.3 * r["risk_max"] \
            + 0.2 * r["outage_norm"]
        assert abs(r["score"] - expected) <= 1e-6


# -- API over committed artifacts --------------------------------------------------

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("api-spo")
    return TestClient(create_app(root=str(root)))


def test_spo_models_endpoint(client):
    r = client.get("/spo/models")
    assert r.status_code == 200
    body = r.json()
    assert body["registry"]["models"]["forecast"]["promoted"] is not None
    assert body["registry"]["models"]["risk"]["promoted"] is not None
    assert body["bundle"]["forecast"]["candidate"] in ("ridge", "hist_gb")


def test_spo_forecast_endpoint(client):
    summary_path = Path(__file__).resolve().parent.parent / "spo_data" / "summary.json"
    import json
    sample = json.loads(summary_path.read_text())["forecast_sample"]
    r = client.post("/spo/forecast", json={
        "feeder_id": sample["feeder_id"], "date": sample["date"]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predicted_kw"]) == 24
    for got, want in zip(body["predicted_kw"], sample["predicted_kw"]):
        assert abs(got - want) <= 0.05


def test_spo_forecast_unknown_feeder(client):
    r = client.post("/spo/forecast", json={
        "feeder_id": "NOPE-99", "date": "2026-11-22"})
    assert r.status_code == 422


def test_spo_report_and_stream_endpoints(client):
    r = client.get("/spo/report")
    assert r.status_code == 200
    assert len(r.json()["interventions"]) == 9
    r = client.get("/spo/stream")
    assert r.status_code == 200
    assert r.json()["accepted"] == 5184
    r = client.get("/spo/risk")
    assert r.status_code == 200
    assert len(r.json()["model"]["top_transformers"]) == 5
