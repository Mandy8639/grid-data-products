import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from grid_data_products.api import create_app

ENGINEER = {"X-Role": "data_engineer"}
STEWARD = {"X-Role": "data_steward"}
ANALYST = {"X-Role": "analyst"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    return TestClient(create_app(root=str(root)))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["products"] == 3


def test_catalog_lists_products_for_any_role(client):
    r = client.get("/catalog/products", headers=ANALYST)
    assert r.status_code == 200
    assert {p["product"] for p in r.json()} == {"grid_hierarchy", "feeder_load", "outage_reliability"}


def test_catalog_rejects_unknown_role(client):
    r = client.get("/catalog/products", headers={"X-Role": "intruder"})
    assert r.status_code == 403


def test_published_data_readable_by_analyst(client):
    r = client.get("/products/feeder_load/data", headers=ANALYST)
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == 1  # defect run held v2; v1 stays published
    assert body["row_count"] == 216


def test_versioned_read_restricted(client):
    r = client.get("/products/feeder_load/data?version=2", headers=ANALYST)
    assert r.status_code == 403
    r = client.get("/products/feeder_load/data?version=2", headers=ENGINEER)
    assert r.status_code == 200


def test_quarantine_restricted_to_privileged(client):
    assert client.get("/ops/quarantine", headers=ANALYST).status_code == 403
    r = client.get("/ops/quarantine", headers=STEWARD)
    assert r.status_code == 200
    assert r.json()["row_count"] == 39


def test_quality_report_shows_failed_gate(client):
    r = client.get("/quality/report")
    assert r.status_code == 200
    feeder = r.json()["gate_reports"]["feeder_load"]
    assert feeder["passed"] is False
    failed = [g for g in feeder["gates"] if not g["passed"]]
    assert [g["type"] for g in failed] == ["quarantine_rate"]


def test_triage_queue_has_open_item(client):
    r = client.get("/triage")
    assert r.status_code == 200
    items = r.json()
    assert len(items) == 1
    assert items[0]["status"] == "awaiting_approval"
    assert items[0]["classification"] == "MIXED_QUALITY_REGRESSION"


def test_run_endpoint_requires_engineer(client):
    assert client.post("/pipeline/run/batch_clean", headers=ANALYST).status_code == 403


def test_approve_flow(client):
    item = client.get("/triage").json()[0]
    assert client.post(f"/triage/{item['id']}/approve", headers=ANALYST).status_code == 403
    r = client.post(f"/triage/{item['id']}/approve", headers=STEWARD)
    assert r.status_code == 200
    assert r.json()["status"] == "resolved"
    data = client.get("/products/feeder_load/data", headers=ANALYST).json()
    assert data["version"] == 3
