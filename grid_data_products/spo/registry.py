"""A gated model registry for the SPO layer.

Deliberately small and mechanical, in the spirit of the platform's
AI registry: a candidate is promoted only when *every* frozen gate
check passes on its holdout metrics. A failed check is recorded with
its threshold and actual value, and the candidate is marked
``rejected`` - the gate does not negotiate, and a human cannot
promote from this module (there is no force flag).

Gate thresholds live here, in one place, and the frozen eval
(``eval_spo``) freezes against them:

* forecast: holdout MAPE <= 0.10 **and** MAPE at least 8% below the
  seasonal-naive baseline on the same holdout.
* risk: holdout ROC AUC >= 0.72 **and** at least 0.03 above the
  age-only baseline on the same holdout.
"""

from __future__ import annotations

import json
from pathlib import Path

GATE = {
    "forecast": {"mape_max": 0.10, "min_improvement_vs_seasonal_naive": 0.08},
    "risk": {"roc_auc_min": 0.72, "min_margin_over_age_baseline": 0.03},
}


def gate_checks(family: str, metrics: dict, baselines: dict) -> list[dict]:
    """Evaluate the frozen gate for one candidate. Pure function."""
    checks = []
    if family == "forecast":
        g = GATE["forecast"]
        checks.append({
            "name": "mape_within_cap",
            "threshold": g["mape_max"], "actual": round(metrics["mape"], 6),
            "passed": metrics["mape"] <= g["mape_max"],
        })
        improvement = 1.0 - metrics["mape"] / baselines["seasonal_naive"]["mape"]
        checks.append({
            "name": "improvement_vs_seasonal_naive",
            "threshold": g["min_improvement_vs_seasonal_naive"],
            "actual": round(improvement, 6),
            "passed": improvement >= g["min_improvement_vs_seasonal_naive"],
        })
    elif family == "risk":
        g = GATE["risk"]
        checks.append({
            "name": "roc_auc_floor",
            "threshold": g["roc_auc_min"], "actual": round(metrics["roc_auc"], 6),
            "passed": metrics["roc_auc"] >= g["roc_auc_min"],
        })
        margin = metrics["roc_auc"] - baselines["age_only_baseline"]["roc_auc"]
        checks.append({
            "name": "margin_over_age_baseline",
            "threshold": g["min_margin_over_age_baseline"],
            "actual": round(margin, 6),
            "passed": margin >= g["min_margin_over_age_baseline"],
        })
    else:
        raise ValueError(f"unknown model family: {family}")
    return checks


class ModelRegistry:
    """JSON-file registry: candidates, gate decisions, promotions."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.exists():
            self._state = json.loads(self.path.read_text())
        else:
            self._state = {"models": {}}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._state, indent=1, sort_keys=True))

    def attempt_promotion(self, family: str, candidate: str, run_id: str,
                          metrics: dict, baselines: dict) -> dict:
        """Register a candidate and run the gate. Returns the record."""
        checks = gate_checks(family, metrics, baselines)
        promoted = all(c["passed"] for c in checks)
        entry = self._state["models"].setdefault(
            family, {"promoted": None, "versions": []})
        version = len(entry["versions"]) + 1
        record = {
            "version": version,
            "candidate": candidate,
            "run_id": run_id,
            "metrics": {k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in metrics.items()},
            "gate_checks": checks,
            "decision": "promoted" if promoted else "rejected",
            "rejection_reasons": [c["name"] for c in checks if not c["passed"]],
        }
        if promoted:
            for prior in entry["versions"]:
                if prior["decision"] == "promoted":
                    prior["decision"] = "superseded"
            entry["promoted"] = {"candidate": candidate, "version": version,
                                 "run_id": run_id}
        entry["versions"].append(record)
        self._save()
        return record

    def promoted(self, family: str) -> dict | None:
        entry = self._state["models"].get(family)
        return entry["promoted"] if entry else None

    def state(self) -> dict:
        return self._state
