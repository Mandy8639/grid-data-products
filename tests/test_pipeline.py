import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from grid_data_products import generate
from grid_data_products.contracts import load_contracts
from grid_data_products.pipeline import Pipeline

CONTRACTS = Path(__file__).resolve().parent.parent / "contracts"


@pytest.fixture(scope="module")
def platform(tmp_path_factory):
    root = tmp_path_factory.mktemp("platform")
    return Pipeline(root, load_contracts(CONTRACTS))


@pytest.fixture(scope="module")
def clean_run(platform):
    return platform.run("batch_clean", generate.batch_clean(), date(2026, 11, 30))


@pytest.fixture(scope="module")
def defect_run(platform, clean_run):
    return platform.run("batch_defect", generate.batch_defect(), date(2026, 12, 1))


def test_clean_run_publishes_all_products(clean_run):
    assert set(clean_run["published"]) == {"grid_hierarchy", "feeder_load", "outage_reliability"}
    assert clean_run["silver_rows"]["quarantined"] == 0
    assert clean_run["triage_opened"] == []


def test_clean_run_layer_counts(clean_run):
    assert clean_run["bronze_rows"]["meter_readings"] == 216 * 24
    assert clean_run["silver_rows"]["meter_readings"] == 216 * 24


def test_defect_run_quarantine_matches_manifest(defect_run):
    assert defect_run["quarantine_histogram"] == generate.DEFECT_MANIFEST
    assert defect_run["silver_rows"]["quarantined"] == generate.DEFECT_TOTAL


def test_defect_run_holds_feeder_load_publication(platform, defect_run):
    assert "feeder_load" not in defect_run["published"]
    entry = platform.catalog.get("feeder_load")
    assert entry["status"] == "gate_failed"
    assert entry["published_version"] == 1  # previous version stays live


def test_defect_run_other_products_still_publish(defect_run):
    assert defect_run["published"].get("grid_hierarchy") == 2
    assert defect_run["published"].get("outage_reliability") == 2


def test_defect_run_opens_one_triage_item(platform, defect_run):
    assert len(defect_run["triage_opened"]) == 1
    item = platform.triage_items()[0]
    assert item["product"] == "feeder_load"
    assert item["failed_gates"] == ["quarantine_rate"]
    assert item["status"] == "awaiting_approval"
    # The planted batch mixes five defect classes; no class reaches 50%.
    assert item["classification"] == "MIXED_QUALITY_REGRESSION"
    assert item["action"] == "full_source_redelivery"
    assert item["requires_human_approval"] is True


def test_quarantine_table_is_auditable(platform, defect_run):
    rows = platform.lakehouse.read("silver", "meter_readings_quarantine")
    assert len(rows) == generate.DEFECT_TOTAL
    assert {r["quarantine_reason"] for r in rows} == set(generate.DEFECT_MANIFEST)


def test_gold_feeder_load_shape(platform, clean_run):
    rows = platform.lakehouse.read("gold", "feeder_load", version=1)
    assert len(rows) == 9 * 24  # 9 feeders x 24 hours
    assert all(r["total_kwh"] >= 0 for r in rows)


def test_approval_republishes_after_redelivery(platform, defect_run):
    item = platform.triage_items()[0]
    result = platform.approve_remediation(item["id"], "data_steward")
    assert result["status"] == "resolved"
    entry = platform.catalog.get("feeder_load")
    assert entry["status"] == "published"
    assert entry["published_version"] == 3


def test_approval_denied_for_business_user(platform):
    item = platform.triage_items()[0]
    from grid_data_products.catalog import AccessDenied

    with pytest.raises(AccessDenied):
        platform.approve_remediation(item["id"], "business_user")
