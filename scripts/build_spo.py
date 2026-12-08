"""Build the committed SPO artifacts (spo_data/) deterministically.

Usage: python scripts/build_spo.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grid_data_products.spo.build import run_build  # noqa: E402


def main() -> None:
    summary = run_build()
    fc_name = summary["forecast"]["selection"]["selected"]
    fc = summary["forecast"]["metrics"][fc_name]
    fc_base = summary["forecast"]["metrics"]["seasonal_naive"]
    risk_name = summary["risk"]["selection"]["selected"]
    risk = summary["risk"]["metrics"][risk_name]
    risk_base = summary["risk"]["metrics"]["age_only_baseline"]
    print(f"forecast {fc_name} MAPE {fc['mape']:.4f} "
          f"vs seasonal-naive {fc_base['mape']:.4f} "
          f"-> gate: {summary['forecast']['gate']['decision']} "
          f"(degraded: {summary['forecast']['degraded_gate']['decision']})")
    print(f"risk {risk_name} AUC {risk['roc_auc']:.4f} "
          f"vs age-only {risk_base['roc_auc']:.4f} "
          f"-> gate: {summary['risk']['gate']['decision']} "
          f"(degraded: {summary['risk']['degraded_gate']['decision']})")
    s = summary["stream"]
    print(f"stream: {s['received']} received, {s['accepted']} accepted, "
          f"{s['duplicates']} duplicates, {s['restatements']} restatements")
    print("top intervention:", summary["report"]["interventions"][0]["feeder_id"],
          summary["report"]["interventions"][0]["score"])


if __name__ == "__main__":
    main()
