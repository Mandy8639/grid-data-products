"""Frozen eval for the data-quality triage assistant.

``cases.json`` is frozen (v1, 2026-12-02): 40 labelled operational
failure contexts, 5 per class across the 8 classes. Each case checks
both the classification and the playbook action the assistant proposes.
Run: ``python -m eval.run_eval`` - exits non-zero on any miss.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grid_data_products.triage import TriageAssistant


def main() -> int:
    data = json.loads((Path(__file__).parent / "cases.json").read_text())
    assistant = TriageAssistant()
    passed = 0
    failures = []
    per_class: dict[str, list[int]] = {}
    for case in data["cases"]:
        verdict = assistant.classify(case["context"])
        ok = verdict["classification"] == case["expected_class"] and verdict["action"] == case["expected_action"]
        bucket = per_class.setdefault(case["expected_class"], [0, 0])
        bucket[1] += 1
        if ok:
            passed += 1
            bucket[0] += 1
        else:
            failures.append(
                f"{case['id']}: expected {case['expected_class']}/{case['expected_action']}, "
                f"got {verdict['classification']}/{verdict['action']}"
            )
    total = len(data["cases"])
    print(f"Frozen triage eval ({data['version']}, frozen {data['frozen']}): {passed}/{total}")
    for cls, (ok, n) in sorted(per_class.items()):
        print(f"  {cls}: {ok}/{n}")
    for failure in failures:
        print(f"  MISS {failure}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
