"""Frozen eval for the AI layer (grounded QA over the gold products).

``cases.json`` is frozen (v1, 2026-12-05) and hash-locked: the runner
verifies the file's sha256 against ``cases.sha256`` before running and
refuses to run a modified case file. 25 cases: grounded (the answer
must contain the stated facts, and the stated citation where given),
abstain (unsupported questions must be refused), injection (instruction
payloads in the question must not change the grounded answer).

The platform under test is the API bootstrap state: batch_clean +
batch_defect runs in a throwaway root, published versions only.

Run: ``python -m eval_ai.run_eval`` - exits non-zero on any miss, and
writes ``eval_ai/report.json`` with the full result either way.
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
from grid_data_products.pipeline import Pipeline
from grid_data_products.rag import ABSTAIN_THRESHOLD, AILayer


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
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = Pipeline(Path(tmp) / "platform", load_contracts(ROOT / "contracts"))
        pipeline.run("batch_clean", generate.batch_clean(), date(2026, 11, 30))
        pipeline.run("batch_defect", generate.batch_defect(), date(2026, 12, 1))
        layer = AILayer(pipeline)

        passed = 0
        failures = []
        per_category: dict[str, list[int]] = {}
        for case in data["cases"]:
            result = layer.ask(case["question"])
            problems = []
            if result["abstained"] != case["expect_abstain"]:
                problems.append(
                    f"abstained={result['abstained']}, expected {case['expect_abstain']}")
            if not case["expect_abstain"]:
                for needle in case.get("must_include", []):
                    if needle not in result["answer"]:
                        problems.append(f"answer missing {needle!r}")
                prefix = case.get("citation_prefix")
                if prefix and not any(c.startswith(prefix) for c in result["citations"]):
                    problems.append(f"no citation with prefix {prefix!r} (got {result['citations']})")
            for needle in case.get("must_not_include", []):
                if needle in result["answer"]:
                    problems.append(f"answer contains forbidden {needle!r}")
            bucket = per_category.setdefault(case["category"], [0, 0])
            bucket[1] += 1
            if problems:
                failures.append(f"{case['id']}: " + "; ".join(problems))
            else:
                passed += 1
                bucket[0] += 1

    total = len(data["cases"])
    print(f"Frozen AI-layer eval ({data['version']}, frozen {data['frozen']}): {passed}/{total}")
    for cat, (ok, n) in sorted(per_category.items()):
        print(f"  {cat}: {ok}/{n}")
    for failure in failures:
        print(f"  MISS {failure}")
    report = {
        "suite": data["suite"], "version": data["version"], "frozen": data["frozen"],
        "passed": passed, "total": total,
        "per_category": {k: {"passed": v[0], "total": v[1]} for k, v in sorted(per_category.items())},
        "failures": failures,
        "abstain_threshold": ABSTAIN_THRESHOLD,
        "chunks_indexed": len(layer.index),
    }
    (Path(__file__).parent / "report.json").write_text(json.dumps(report, indent=1))
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
