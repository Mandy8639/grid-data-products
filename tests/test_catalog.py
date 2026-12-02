import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from grid_data_products.catalog import AccessDenied, Catalog
from grid_data_products.contracts import load_contracts

CONTRACTS = Path(__file__).resolve().parent.parent / "contracts"


@pytest.fixture
def catalog(tmp_path):
    cat = Catalog(tmp_path / "catalog.json")
    for contract in load_contracts(CONTRACTS).values():
        cat.register(contract)
    return cat


def test_register_and_get(catalog):
    entry = catalog.get("feeder_load")
    assert entry["owner"] == "data-products-team"
    assert entry["status"] == "unpublished"
    assert entry["published_version"] is None


def test_publish_updates_entry(catalog):
    catalog.publish("feeder_load", 3)
    entry = catalog.get("feeder_load")
    assert entry["published_version"] == 3
    assert entry["status"] == "published"


def test_gold_readable_by_all_roles(catalog):
    for role in ("data_engineer", "data_steward", "analyst", "business_user"):
        assert catalog.can_read(role, "gold") is True


def test_silver_restricted_to_privileged(catalog):
    assert catalog.can_read("data_engineer", "silver") is True
    assert catalog.can_read("data_steward", "silver") is True
    assert catalog.can_read("analyst", "silver") is False
    assert catalog.can_read("business_user", "bronze") is False


def test_unknown_role_denied(catalog):
    with pytest.raises(AccessDenied):
        catalog.list_products("intruder")


def test_only_engineer_publishes(catalog):
    catalog.require_publish("data_engineer")
    with pytest.raises(AccessDenied):
        catalog.require_publish("analyst")


def test_approve_restricted(catalog):
    catalog.require_approve("data_steward")
    with pytest.raises(AccessDenied):
        catalog.require_approve("business_user")
