"""Build the AI layer's committed artifacts.

Bootstraps the platform exactly as the API does (batch_clean +
batch_defect in a throwaway root), builds the vector index over the
published gold products, and writes:

* ``sql/ai_chunks_pgvector.sql`` - the pgvector ingestion artifact
  (real DDL + INSERTs for the exact chunks the local index serves).
* ``registry/ai_registry.json`` - the lifecycle registry entry for the
  retrieval layer, scored by the frozen ``eval_ai`` report on disk
  (run ``python -m eval_ai.run_eval`` first). Promotion is mechanical:
  only a full-pass eval promotes; anything less stays a candidate.

Usage: python scripts/build_ai_artifacts.py
"""

import json
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grid_data_products import generate
from grid_data_products.contracts import load_contracts
from grid_data_products.pipeline import Pipeline
from grid_data_products.rag import AI_LAYER_VERSION, AILayer
from grid_data_products.registry import AIRegistry


def main() -> None:
    report_path = ROOT / "eval_ai" / "report.json"
    if not report_path.exists():
        raise SystemExit("eval_ai/report.json missing - run `python -m eval_ai.run_eval` first")
    report = json.loads(report_path.read_text())

    with tempfile.TemporaryDirectory() as tmp:
        pipeline = Pipeline(Path(tmp) / "platform", load_contracts(ROOT / "contracts"))
        pipeline.run("batch_clean", generate.batch_clean(), date(2026, 11, 30))
        pipeline.run("batch_defect", generate.batch_defect(), date(2026, 12, 1))
        layer = AILayer(pipeline)

        sql_path = ROOT / "sql" / "ai_chunks_pgvector.sql"
        sql_path.parent.mkdir(exist_ok=True)
        sql_path.write_text(layer.index.to_pgvector_sql())
        print(f"wrote {sql_path} ({len(layer.index)} chunks)")

        registry = AIRegistry()
        entry = registry.register(
            name="gold-products-rag",
            version=AI_LAYER_VERSION,
            kind="embeddings+retrieval (feature-hashed, pgvector-shaped)",
            eval_suite=f"eval_ai {report['version']} (frozen {report['frozen']})",
            eval_passed=report["passed"],
            eval_total=report["total"],
            artifact="sql/ai_chunks_pgvector.sql",
        )
        print(f"registered {entry['name']} v{entry['version']}: "
              f"{entry['eval_score']['passed']}/{entry['eval_score']['total']} -> {entry['state']}")


if __name__ == "__main__":
    main()
