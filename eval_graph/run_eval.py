"""Frozen exact-match eval for the knowledge-graph layer.

``cases.json`` is frozen (v1, 2026-12-05) and hash-locked the same way
as ``eval_ai``. Every case calls one graph query and compares the full
result for exact equality - no partial credit. GR-11 runs
``impact_of_quarantine`` over the defect batch's real silver quarantine
table (the platform is built in a throwaway root, batch_clean +
batch_defect).

Run: ``python -m eval_graph.run_eval`` - exits non-zero on any miss.
"""

import hashlib
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grid_data_products import generate
from grid_data_products.contracts import load_contracts
from grid_data_products.graph import GridGraph
from grid_data_products.pipeline import Pipeline


def _check_lock() -> dict:
    cases_path = Path(__file__).parent / "cases.json"
    expected = (Path(__file__).parent / "cases.sha256").read_text().strip()
    actual = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    if actual != expected:
        print(f"HASH LOCK FAILED: cases.json sha256 {actual} != locked {expected}")
        raise SystemExit(2)
    return json.loads(cases_path.read_text())


def main() -> int:
    data = _check_lock()
    graph = GridGraph(generate.grid_hierarchy())
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = Pipeline(Path(tmp) / "platform", load_contracts(ROOT / "contracts"))
        pipeline.run("batch_clean", generate.batch_clean(), date(2026, 11, 30))
        pipeline.run("batch_defect", generate.batch_defect(), date(2026, 12, 1))
        quarantine = pipeline.lakehouse.read("silver", "meter_readings_quarantine")

        passed = 0
        failures = []
        for case in data["cases"]:
            fn = getattr(graph, case["fn"])
            if case["fn"] == "impact_of_quarantine":
                actual = fn(quarantine)
            else:
                actual = fn(*case["args"])
            if actual == case["expected"]:
                passed += 1
            else:
                failures.append(f"{case['id']}: {case['fn']}({case['args']}) mismatch")
    total = len(data["cases"])
    print(f"Frozen graph eval ({data['version']}, frozen {data['frozen']}): {passed}/{total}")
    for failure in failures:
        print(f"  MISS {failure}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
