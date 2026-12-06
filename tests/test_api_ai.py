import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from grid_data_products.api import create_app

ENGINEER = {"X-Role": "data_engineer"}
ANALYST = {"X-Role": "analyst"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("api_ai")
    return TestClient(create_app(root=str(root)))


def test_ai_ask_grounded(client):
    r = client.post("/ai/ask", json={
        "question": "How many meters does feeder SUB-01-F1 have?"})
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is False
    assert "24 meters" in body["answer"]
    assert body["citations"]


def test_ai_ask_abstains(client):
    r = client.post("/ai/ask", json={
        "question": "What will the weather be tomorrow in Abu Dhabi?"})
    assert r.status_code == 200
    assert r.json()["abstained"] is True


def test_ai_index_reports_chunks(client):
    r = client.get("/ai/index")
    assert r.status_code == 200
    assert r.json()["chunks"] == 248


def test_ai_registry_has_the_layer_entry(client):
    r = client.get("/ai/registry")
    assert r.status_code == 200
    entries = r.json()
    assert any(e["name"] == "gold-products-rag" for e in entries)


def test_graph_endpoints(client):
    assert client.get("/graph/stats").json()["meters"] == 216
    r = client.get("/graph/meters", params={"feeder": "SUB-01-F1"})
    assert len(r.json()["meters"]) == 24
    r = client.get("/graph/lineage/SUB-02-F3-T2-M5")
    assert r.json()["path"] == ["SUB-02-F3-T2-M5", "SUB-02-F3-T2", "SUB-02-F3", "SUB-02"]
    assert client.get("/graph/lineage/NOPE").status_code == 404
    assert client.get("/graph/meters").status_code == 400


def test_graph_impact_is_role_gated(client):
    assert client.get("/graph/impact/quarantine", headers=ANALYST).status_code == 403
    r = client.get("/graph/impact/quarantine", headers=ENGINEER)
    assert r.status_code == 200
    body = r.json()
    assert body["quarantined_rows"] == 39
    assert body["unknown_meters"] == [f"GHOST-00{i}" for i in range(1, 7)]
