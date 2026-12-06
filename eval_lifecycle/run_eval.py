"""Frozen eval for the Customer Lifecycle Models layer.

``cases.json`` is frozen (v1, 2026-12-06) and hash-locked: the
runner verifies the file's sha256 against ``cases.sha256`` before
running and refuses to run a modified case file.

The runner re-executes the layer end to end in throwaway locations -
dataset regeneration, tuning + calibration + baselines for both
targets, the trial analysis, a fresh MLflow registry round-trip, a
freshly packaged serving bundle, the monitoring recomputation - and
checks the frozen expectations in ``cases.json``. Metric cases carry
tolerances; structural cases (hash lock, split sizes, selection
identity) are exact. The PySpark ML numbers are *not* re-executed
here (that run needs the Spark venv + JVM, like the platform's other
Spark run); LC-09 reconciles the committed ``spark/lifecycle_results
.json`` against this run's scikit-learn reference models, and the
Spark split counts against the dataset itself.

Run: ``python -m eval_lifecycle.run_eval`` - exits non-zero on any
miss, and writes ``eval_lifecycle/report.json`` either way.
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grid_data_products.lifecycle import dataset as ds  # noqa: E402
from grid_data_products.lifecycle import serving, tracking  # noqa: E402
from grid_data_products.lifecycle.train import run_training  # noqa: E402


def _check_lock() -> dict:
    cases_path = Path(__file__).parent / "cases.json"
    expected = (Path(__file__).parent / "cases.sha256").read_text().strip()
    actual = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    if actual != expected:
        print(f"HASH LOCK FAILED: cases.json sha256 {actual} != locked {expected}")
        raise SystemExit(2)
    return json.loads(cases_path.read_text())


def _close(a: float, b: float, tol: float) -> bool:
    return abs(float(a) - float(b)) <= tol


class Context:
    """One full layer execution, shared by every case."""

    def __init__(self):
        self.rows = ds.generate_rows()
        self.digest = ds.sha256_of(self.rows)
        self.results, self.fitted = run_training(self.rows, self.digest)
        self.holdout = [r for r in self.rows if r["split"] == "holdout"]
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.bundle_dir = tmp / "bundle"
        serving.save_bundle(self.fitted,
                            {t: self.results["targets"][t]
                             for t in self.fitted},
                            self.digest, self.bundle_dir)
        self.store_dir = tmp / "mlruns"
        self.registry = {}
        for target in ("churned", "upgrade"):
            self.registry[target] = tracking.log_and_register(
                self.results["targets"][target],
                self.fitted[target]["model"], self.store_dir, self.digest)
        shifted = ds.generate_shifted_rows()
        ref = [s["probability"] for s in serving.score(
            self.bundle_dir, "churned", self.holdout)]
        cur = [s["probability"] for s in serving.score(
            self.bundle_dir, "churned", shifted)]
        self.monitoring = serving.monitoring_report(
            self.holdout, shifted, ref, cur)
        spark_path = ROOT / "spark" / "lifecycle_results.json"
        self.spark = (json.loads(spark_path.read_text())
                      if spark_path.exists() else None)


def check_dataset_lock_and_regeneration(ctx, case):
    problems = []
    if len(ctx.rows) != case["rows"]:
        problems.append(f"rows {len(ctx.rows)} != {case['rows']}")
    locked = ds.LOCK_PATH.read_text().strip()
    if ctx.digest != locked:
        problems.append("regenerated dataset hash != committed lock")
    if ds.check_lock() != locked:
        problems.append("committed dataset file != its lock")
    return problems


def check_prevalence(ctx, case):
    problems = []
    n = len(ctx.rows)
    for target, key in (("churned", "churn_prevalence"),
                        ("upgrade", "upgrade_prevalence")):
        p = sum(r[target] for r in ctx.rows) / n
        if not _close(p, case[key], case["tolerance"]):
            problems.append(f"{target} prevalence {p:.4f} != {case[key]}")
    return problems


def check_split_sizes_and_stratification(ctx, case):
    problems = []
    for split, size in case["sizes"].items():
        part = [r for r in ctx.rows if r["split"] == split]
        if len(part) != size:
            problems.append(f"{split} size {len(part)} != {size}")
        p = sum(r["churned"] for r in part) / len(part)
        if not _close(p, case["churn_prevalence_per_split"],
                      case["tolerance"]):
            problems.append(f"{split} churn prevalence {p:.4f} off")
    return problems


def check_validation_only_selection(ctx, case):
    problems = []
    for target, res in ctx.results["targets"].items():
        sel = res["selection"]
        if sel["source"] != case["selection_source"]:
            problems.append(f"{target}: selection source {sel['source']}")
        if sel["holdout_scored_once"] is not True:
            problems.append(f"{target}: holdout discipline flag missing")
        if len(sel["grid"]) != case["grid_size_per_target"]:
            problems.append(f"{target}: grid size {len(sel['grid'])}")
        want = case["selected"][target]
        got = sel["selected"]
        if got["model"] != want["model"] or got["config"] != want["config"]:
            problems.append(
                f"{target}: selected {got['model']}#{got['config']} != "
                f"frozen {want['model']}#{want['config']}")
    return problems


def check_holdout_metrics(ctx, case):
    target = case["target"]
    res = ctx.results["targets"][target]
    cal = res["holdout"]["calibrated_selected"]
    problems = []
    if not _close(cal["roc_auc"], case["roc_auc"], case["roc_auc_tolerance"]):
        problems.append(f"AUC {cal['roc_auc']} != {case['roc_auc']}")
    margin = res["margins"]["roc_auc_over_best_baseline"]
    if not _close(margin, case["margin_over_best_baseline"],
                  case["margin_tolerance"]):
        problems.append(f"margin {margin} != {case['margin_over_best_baseline']}")
    if "f1" in case and not _close(cal["f1"], case["f1"], case["f1_tolerance"]):
        problems.append(f"F1 {cal['f1']} != {case['f1']}")
    if case.get("hand_rule_f1_exceeds_model_f1"):
        if not res["baselines_holdout"]["hand_rule"]["f1"] > cal["f1"]:
            problems.append("frozen fact changed: hand-rule F1 no longer "
                            "exceeds the model's F1 at 0.5")
    if "calibrated_f1_at_0_5_max" in case:
        if cal["f1"] > case["calibrated_f1_at_0_5_max"]:
            problems.append(f"calibrated F1 {cal['f1']} exceeds the frozen "
                            f"{case['calibrated_f1_at_0_5_max']} (the frozen "
                            "expectation is that it is ~0)")
    return problems


def check_calibration_reported_both_ways(ctx, case):
    problems = []
    for target in ("churned", "upgrade"):
        got = ctx.results["targets"][target]["calibration"]
        want = case[target]
        for key in ("brier_before", "brier_after", "ece_before", "ece_after"):
            if not _close(got[key], want[key], want["tolerance"]):
                problems.append(f"{target} {key} {got[key]} != {want[key]}")
    return problems


def check_permutation_importance(ctx, case):
    problems = []
    churn_imp = ctx.results["targets"]["churned"]["explainability"]
    if churn_imp["top_feature"] != case["churn_top1"]:
        problems.append(f"churn top feature {churn_imp['top_feature']}")
    top3 = list(churn_imp["permutation_importance"])[:3]
    extra = [f for f in top3 if f not in case["churn_top3_subset_of"]]
    if extra:
        problems.append(f"churn top-3 includes non-driver(s): {extra}")
    up_imp = ctx.results["targets"]["upgrade"]["explainability"]
    if up_imp["top_feature"] != case["upgrade_top1"]:
        problems.append(f"upgrade top feature {up_imp['top_feature']}")
    return problems


def check_spark_ml_agrees(ctx, case):
    problems = []
    if ctx.spark is None:
        return ["spark/lifecycle_results.json missing - run "
                "spark/run_spark_lifecycle.py in the Spark venv first"]
    tol = case["tolerance"]
    ref = ctx.results["reference_defaults_holdout_roc_auc"]
    pairs = (("logistic_regression", "logistic_regression_default"),
             ("gbt_classifier", "hist_gradient_boosting_default"))
    for target in ("churned", "upgrade"):
        for spark_name, sk_name in pairs:
            s = ctx.spark["targets"][target][spark_name]["holdout_roc_auc"]
            k = ref[target][sk_name]
            if not _close(s, k, tol):
                problems.append(f"{target} {spark_name}: spark {s} vs "
                                f"sklearn {k} (tol {tol})")
    counts = {r["split"]: 0 for r in ctx.rows}
    for r in ctx.rows:
        counts[r["split"]] += 1
    for split, size in counts.items():
        got = ctx.spark["dataset"]["splits"][split]["rows"]
        if got != size:
            problems.append(f"spark split {split}: {got} != {size}")
    return problems


def check_mlflow_registry_round_trip(ctx, case):
    problems = []
    for target, entry in ctx.registry.items():
        if entry["version"] != case["version_expected"]:
            problems.append(f"{target}: version {entry['version']}")
        if entry["status"] != "READY":
            problems.append(f"{target}: status {entry['status']}")
        want = ctx.results["targets"][target]["holdout"][
            "calibrated_selected"]["roc_auc"]
        got = entry["metrics"].get("holdout_roc_auc")
        if got is None or not _close(got, want, case["metric_tolerance"]):
            problems.append(f"{target}: registry AUC {got} != {want}")
    return problems


def check_bundle_scores_frozen_sample(ctx, case):
    problems = []
    sample = ctx.holdout[:5]
    for target, expected in case["expected"].items():
        out = serving.score(ctx.bundle_dir, target, sample)
        for entry in out:
            want = expected[entry["customer_id"]]
            if not _close(entry["probability"], want, case["tolerance"]):
                problems.append(f"{target} {entry['customer_id']}: "
                                f"{entry['probability']} != {want}")
            if entry["bundle_version"] != "1" or entry["model"] != target:
                problems.append(f"{target}: output contract broken")
    return problems


def check_shifted_batch_flagged(ctx, case):
    problems = []
    mon = ctx.monitoring
    top = max(mon["features"], key=lambda f: mon["features"][f]["psi"])
    if top != case["top_psi_feature"]:
        problems.append(f"top PSI feature {top} != {case['top_psi_feature']}")
    for feature in case["materially_drifted_includes"]:
        if feature not in mon["materially_drifted"]:
            problems.append(f"{feature} not flagged as materially drifted")
    if not _close(mon["score_psi"], case["score_psi"],
                  case["score_psi_tolerance"]):
        problems.append(f"score PSI {mon['score_psi']} != {case['score_psi']}")
    return problems


def check_retention_trial_analysis(ctx, case):
    exp = ctx.results["experiment"]
    problems = []
    if not _close(exp["control"]["rate"], case["control_rate"], 0.001):
        problems.append(f"control rate {exp['control']['rate']}")
    if not _close(exp["treatment"]["rate"], case["treatment_rate"], 0.001):
        problems.append(f"treatment rate {exp['treatment']['rate']}")
    if not _close(exp["effect"]["diff"], case["diff"], case["diff_tolerance"]):
        problems.append(f"diff {exp['effect']['diff']} != {case['diff']}")
    lo, hi = exp["effect"]["ci_diff"]
    if not (_close(lo, case["ci_lo"], case["ci_tolerance"])
            and _close(hi, case["ci_hi"], case["ci_tolerance"])):
        problems.append(f"CI [{lo}, {hi}] != frozen")
    if exp["test"]["significant"] != case["significant"]:
        problems.append(f"significant={exp['test']['significant']}")
    if case["significant"] and not exp["test"]["p_value"] < case["p_value_max"]:
        problems.append(f"p {exp['test']['p_value']} >= {case['p_value_max']}")
    if exp["planned_n_per_arm_for_mde"] != case["planned_n_per_arm"]:
        problems.append(f"planned n {exp['planned_n_per_arm_for_mde']}")
    if not _close(exp["achieved_power_at_observed_effect"],
                  case["achieved_power"], case["power_tolerance"]):
        problems.append("achieved power off")
    return problems


CHECKS = {
    "dataset_lock_and_regeneration": check_dataset_lock_and_regeneration,
    "prevalence": check_prevalence,
    "split_sizes_and_stratification": check_split_sizes_and_stratification,
    "validation_only_selection": check_validation_only_selection,
    "holdout_metrics": check_holdout_metrics,
    "calibration_reported_both_ways": check_calibration_reported_both_ways,
    "permutation_importance_finds_planted_drivers":
        check_permutation_importance,
    "spark_ml_agrees_with_sklearn_defaults": check_spark_ml_agrees,
    "mlflow_registry_round_trip": check_mlflow_registry_round_trip,
    "bundle_scores_frozen_sample": check_bundle_scores_frozen_sample,
    "shifted_batch_flagged": check_shifted_batch_flagged,
    "retention_trial_analysis": check_retention_trial_analysis,
}


def main() -> int:
    data = _check_lock()
    ctx = Context()
    passed = 0
    failures = []
    per_category: dict[str, list[int]] = {}
    for case in data["cases"]:
        checker = CHECKS[case["check"]]
        try:
            problems = checker(ctx, case)
        except Exception as exc:  # a crashed check is a failed case
            problems = [f"check raised {type(exc).__name__}: {exc}"]
        bucket = per_category.setdefault(case["category"], [0, 0])
        bucket[1] += 1
        if problems:
            failures.append(f"{case['id']}: " + "; ".join(problems))
        else:
            passed += 1
            bucket[0] += 1

    total = len(data["cases"])
    print(f"Frozen lifecycle eval ({data['version']}, frozen "
          f"{data['frozen']}): {passed}/{total}")
    for cat, (ok, n) in sorted(per_category.items()):
        print(f"  {cat}: {ok}/{n}")
    for failure in failures:
        print(f"  MISS {failure}")
    report = {
        "suite": data["suite"], "version": data["version"],
        "frozen": data["frozen"], "passed": passed, "total": total,
        "per_category": {k: {"passed": v[0], "total": v[1]}
                         for k, v in sorted(per_category.items())},
        "failures": failures,
    }
    (Path(__file__).parent / "report.json").write_text(
        json.dumps(report, indent=1))
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
