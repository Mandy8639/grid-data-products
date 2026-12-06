import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grid_data_products.registry import AIRegistry


def _register(registry, passed, total):
    return registry.register(
        name="gold-products-rag", version="1.0.0", kind="retrieval",
        eval_suite="eval_ai v1", eval_passed=passed, eval_total=total,
        artifact="sql/ai_chunks_pgvector.sql")


def test_full_pass_promotes(tmp_path):
    entry = _register(AIRegistry(tmp_path / "reg.json"), 25, 25)
    assert entry["state"] == "promoted"
    assert entry["eval_score"] == {"passed": 25, "total": 25}


def test_partial_pass_stays_candidate(tmp_path):
    entry = _register(AIRegistry(tmp_path / "reg.json"), 24, 25)
    assert entry["state"] == "candidate"


def test_registry_persists_and_replaces_same_version(tmp_path):
    path = tmp_path / "reg.json"
    _register(AIRegistry(path), 24, 25)
    _register(AIRegistry(path), 25, 25)
    entries = AIRegistry(path).entries()
    assert len(entries) == 1
    assert entries[0]["state"] == "promoted"
