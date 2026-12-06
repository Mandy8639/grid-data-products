import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grid_data_products.vectorstore import DIM, VectorIndex, embed, tokenize


def test_tokenize_stems_and_drops_stopwords():
    tokens = tokenize("What were the quarantined readings and events?")
    assert "quarantin" in tokens  # quarantined -> stemmed
    assert "event" in tokens      # events -> stemmed
    assert "what" not in tokens and "the" not in tokens


def test_tokenize_keeps_hour_stamp_as_one_token():
    tokens = tokenize("load at 2026-11-30T07 please")
    assert "hour:2026-11-30t07" in tokens


def test_embed_is_deterministic_and_unit_norm():
    a, b = embed("feeder load summary"), embed("feeder load summary")
    assert a == b
    assert abs(sum(v * v for v in a) ** 0.5 - 1.0) < 1e-9
    assert len(a) == DIM


def _index() -> VectorIndex:
    idx = VectorIndex()
    idx.add("a", "Feeder F1 had 3 outage events totalling 180 minutes.",
            "Feeder F1 had 3 outage events.", {"product": "outage_reliability", "kind": "feeder_outages"})
    idx.add("b", "Feeder F1 total metered load at hour 2026-11-30T07 was 29.7 kWh.",
            "Feeder F1 load was 29.7 kWh.", {"product": "feeder_load", "kind": "hourly_load"})
    idx.add("c", "Feeder F2 is fed by substation S2 with 24 meters.",
            "Feeder F2 is fed by substation S2.", {"product": "grid_hierarchy", "kind": "feeder_profile"})
    idx.finalize()
    return idx


def test_search_ranks_the_matching_chunk_first():
    idx = _index()
    assert idx.search("how many outage events did feeder F1 have?")[0]["chunk_id"] == "a"
    assert idx.search("load of feeder F1 at 2026-11-30T07")[0]["chunk_id"] == "b"


def test_unseen_tokens_carry_no_weight():
    idx = _index()
    results = idx.search("zanzibar quixotic blimp")
    assert all(r["score"] == 0.0 for r in results)


def test_save_load_roundtrip(tmp_path):
    idx = _index()
    path = tmp_path / "index.json"
    idx.save(path)
    loaded = VectorIndex.load(path)
    assert len(loaded) == 3
    assert loaded.search("outage events feeder F1")[0]["chunk_id"] == "a"


def test_pgvector_sql_is_real_and_complete():
    idx = _index()
    sql = idx.to_pgvector_sql()
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in sql
    assert f"vector({DIM})" in sql
    assert sql.count("INSERT INTO ai_chunks") == 3
    assert "vector_cosine_ops" in sql
