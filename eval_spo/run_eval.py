"""Frozen eval for the SPO analytics layer.

``cases.json`` is frozen (v1, 2026-12-08) and hash-locked: the
runner verifies the file's sha256 against ``cases.sha256`` before
running and refuses to run a modified case file.

The runner re-executes the layer end to end in a throwaway location
(full deterministic build: training with validation-only selection,
registry gate on real and degraded candidates, simulated stream,
report pack) and checks the frozen expectations. Two cases (report
reconciliation, ranked-list fidelity) recompute the expected values
with an *independent* implementation written in this file, so the
report cannot grade its own homework. The serving case goes through
the real FastAPI app against the committed bundle.

Run: ``python -m eval_spo.run_eval`` - exits non-zero on any miss,
and writes ``eval_spo/report.json`` either way.
"""

import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grid_data_products import generate  # noqa: E402
from grid_data_products.spo import data as spo_data  # noqa: E402
from grid_data_products.spo import serving, streaming  # noqa: E402
from grid_data_products.spo.build import run_build  # noqa: E402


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
    """One full SPO build in a temp dir, shared by every case."""

    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name) / "spo_data"
        self.summary = run_build(self.out)
        self.bundle = self.out / "serving" / "v1"
        self.load_rows = spo_data.load_series()
        self.risk_scores = serving.risk_scores(self.bundle)
        delivery, manifest = spo_data.stream_delivery()
        self.manifest = manifest
        self.proc = streaming.run_delivery(delivery, manifest)
        self.reference = streaming.reference_aggregates(
            spo_data.base_stream_events())
        self._client = None

    def client(self):
        if self._client is None:
            from fastapi.testclient import TestClient
            from grid_data_products.api import create_app
            root = Path(self._tmp.name) / "platform"
            self._client = TestClient(create_app(root=str(root)))
        return self._client


# -- independent recomputation (SPO-06 / SPO-07) ------------------------------
# Written separately from grid_data_products.spo.reporting on purpose:
# the report pack is checked against a second implementation of the
# stated rule, not against its own code.

def _independent_components(ctx):
    peaks = {"train": {}, "holdout": {}}
    for r in ctx.load_rows:
        per = peaks[r["split"]].setdefault(r["feeder_id"], {})
        per[r["date"]] = max(per.get(r["date"], 0.0), r["load_kw"])
    cm = {}
    for e in generate.outage_events():
        mins = (datetime.fromisoformat(e["restored_at"])
                - datetime.fromisoformat(e["started_at"])).total_seconds() / 60
        cm[e["feeder_id"]] = cm.get(e["feeder_id"], 0.0) \
            + mins * e["customers_interrupted"]
    tx_feeder = {t["transformer_id"]: t["feeder_id"]
                 for t in spo_data.transformers()}
    growth, risk_max = {}, {}
    for f in spo_data.feeders():
        tr = peaks["train"][f]
        ho = peaks["holdout"][f]
        growth[f] = (sum(ho.values()) / len(ho)) / (sum(tr.values()) / len(tr)) - 1
        risk_max[f] = max(ctx.risk_scores[t] for t in tx_feeder
                          if tx_feeder[t] == f)
    max_g = max(growth.values())
    max_cm = max(cm.values())
    return {f: {"growth": growth[f], "growth_norm": growth[f] / max_g,
                "risk_max": risk_max[f],
                "outage_customer_minutes": cm.get(f, 0.0),
                "outage_norm": cm.get(f, 0.0) / max_cm}
            for f in spo_data.feeders()}


# -- cases ---------------------------------------------------------------------

def check_forecast_beats_baselines(ctx, case):
    problems = []
    m = ctx.summary["forecast"]["metrics"]
    sel = ctx.summary["forecast"]["selection"]
    if sel["selected"] != case["selected"]:
        problems.append(f"selected {sel['selected']} != {case['selected']}")
    cand = m[case["selected"]]
    if not _close(cand["mape"], case["mape"], case["mape_tolerance"]):
        problems.append(f"candidate MAPE {cand['mape']} != {case['mape']}")
    for base in ("seasonal_naive", "naive"):
        if not _close(m[base]["mape"], case[f"{base}_mape"],
                      case["baseline_tolerance"]):
            problems.append(f"{base} MAPE {m[base]['mape']} off")
    improvement = 1 - cand["mape"] / m["seasonal_naive"]["mape"]
    if not _close(improvement, case["improvement"],
                  case["improvement_tolerance"]):
        problems.append(f"improvement {improvement:.4f} != {case['improvement']}")
    if not cand["mape"] < m["seasonal_naive"]["mape"]:
        problems.append("candidate does not beat seasonal-naive")
    return problems


def check_promotion_gate_refuses_degraded(ctx, case):
    problems = []
    reg = json.loads((ctx.out / "registry.json").read_text())
    for family in ("forecast", "risk"):
        promoted = reg["models"][family]["promoted"]
        if not promoted or promoted["candidate"] != case[f"{family}_promoted"]:
            problems.append(f"{family} promoted: {promoted}")
        degraded = [v for v in reg["models"][family]["versions"]
                    if v["candidate"].endswith("_degraded")]
        if len(degraded) != 1:
            problems.append(f"{family}: {len(degraded)} degraded records")
            continue
        rec = degraded[0]
        if rec["decision"] != "rejected":
            problems.append(f"{family} degraded decision {rec['decision']}")
        if sorted(rec["rejection_reasons"]) != case[f"degraded_{family}_reasons"]:
            problems.append(
                f"{family} degraded reasons {rec['rejection_reasons']} "
                f"!= {case[f'degraded_{family}_reasons']}")
    return problems


def check_api_reproduction_and_latency(ctx, case):
    problems = []
    client = ctx.client()
    r = client.get("/spo/models")
    if r.status_code != 200:
        return [f"GET /spo/models -> {r.status_code}"]
    reg = r.json()["registry"]
    for family in ("forecast", "risk"):
        if reg["models"][family]["promoted"] is None:
            problems.append(f"{family} has no promoted model via API")
    r = client.post("/spo/forecast", json={
        "feeder_id": case["feeder"], "date": case["date"]})
    if r.status_code != 200:
        return problems + [f"POST /spo/forecast -> {r.status_code}"]
    pred = r.json()["predicted_kw"]
    if len(pred) != len(case["expected_predictions"]):
        problems.append(f"{len(pred)} predictions, "
                        f"expected {len(case['expected_predictions'])}")
    else:
        worst = max(abs(a - b) for a, b in zip(pred, case["expected_predictions"]))
        if worst > case["tolerance"]:
            problems.append(f"worst prediction drift {worst} > {case['tolerance']}")
    times = []
    for _ in range(case["latency_calls"]):
        t0 = time.perf_counter()
        client.get("/spo/models")
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p95 = times[int(0.95 * len(times)) - 1]
    if p95 > case["p95_latency_ms_max"]:
        problems.append(f"p95 latency {p95:.1f}ms > {case['p95_latency_ms_max']}ms")
    return problems


def check_stream_exactly_once(ctx, case):
    problems = []
    s = ctx.proc.summary()
    for key in ("received", "accepted", "duplicates", "aggregate_keys"):
        if s[key] != case[key]:
            problems.append(f"{key} {s[key]} != {case[key]}")
    if set(ctx.proc.aggregates) != set(ctx.reference):
        problems.append("aggregate key sets differ from reference")
        return problems
    for key, agg in ctx.reference.items():
        got = ctx.proc.aggregates[key]
        if got["readings"] != agg["readings"]:
            problems.append(f"{key} readings {got['readings']} != {agg['readings']}")
        if not _close(got["kwh"], agg["kwh"], case["kwh_tolerance"]):
            problems.append(f"{key} kwh {got['kwh']} != {agg['kwh']}")
    return problems


def check_late_restatement(ctx, case):
    problems = []
    restatements = ctx.proc.restatements
    if len(restatements) != case["restatements"]:
        problems.append(f"{len(restatements)} restatements != {case['restatements']}")
    keys = {(r["feeder_id"], r["interval_start"]) for r in restatements}
    if len(keys) != case["distinct_keys"]:
        problems.append(f"{len(keys)} distinct keys != {case['distinct_keys']}")
    for r in restatements:
        if not _close(r["delta_kwh"], r["after_kwh"] - r["before_kwh"],
                      case["kwh_tolerance"]):
            problems.append("restatement delta inconsistent")
    # Per key, the restatements form a chain: each starts where the
    # previous one ended, and the last one lands on the reference
    # truth (a key can be restated several times).
    by_key: dict[tuple, list] = {}
    for r in restatements:
        by_key.setdefault((r["feeder_id"], r["interval_start"]), []).append(r)
    for key, chain in by_key.items():
        for prev, cur in zip(chain, chain[1:]):
            if not _close(cur["before_kwh"], prev["after_kwh"],
                          case["kwh_tolerance"]):
                problems.append(f"{key} restatement chain broken")
        ref = ctx.reference[key]
        if not _close(chain[-1]["after_kwh"], ref["kwh"], case["kwh_tolerance"]):
            problems.append(f"{key} final restated value "
                            f"{chain[-1]['after_kwh']} != truth {ref['kwh']}")
    return problems


def check_report_reconciles(ctx, case):
    problems = []
    report = ctx.summary["report"]
    indep = _independent_components(ctx)
    by_feeder = {c["feeder_id"]: c for c in report["load_summary"]}
    for f, want in indep.items():
        got = by_feeder[f]
        for key in ("growth", "risk_max"):
            if not _close(got[key], want[key], case["tolerance"]):
                problems.append(f"{f} {key} {got[key]} != {want[key]}")
        if not _close(got["outage_customer_minutes"],
                      want["outage_customer_minutes"], 1.0):
            problems.append(f"{f} outage CM {got['outage_customer_minutes']} "
                            f"!= {want['outage_customer_minutes']}")
    fc = ctx.summary["forecast"]["metrics"][
        ctx.summary["forecast"]["selection"]["selected"]]
    if not _close(report["forecast"]["mape"], fc["mape"], case["tolerance"]):
        problems.append("report forecast MAPE != registry-run metrics")
    rk = ctx.summary["risk"]["metrics"][
        ctx.summary["risk"]["selection"]["selected"]]
    if not _close(report["risk"]["roc_auc"], rk["roc_auc"], case["tolerance"]):
        problems.append("report risk AUC != registry-run metrics")
    return problems


def check_ranked_list_rule_fidelity(ctx, case):
    problems = []
    ranked = ctx.summary["report"]["interventions"]
    order = [r["feeder_id"] for r in ranked]
    if order != case["expected_order"]:
        problems.append(f"order {order} != {case['expected_order']}")
    w = case["weights"]
    indep = _independent_components(ctx)
    for r in ranked:
        c = indep[r["feeder_id"]]
        want = (w["growth"] * c["growth_norm"] + w["risk"] * c["risk_max"]
                + w["outage"] * c["outage_norm"])
        if not _close(r["score"], want, case["score_tolerance"]):
            problems.append(f"{r['feeder_id']} score {r['score']} != {want}")
    if [r["rank"] for r in ranked] != list(range(1, len(ranked) + 1)):
        problems.append("ranks are not 1..N in order")
    return problems


CHECKS = {
    "forecast_beats_baselines": check_forecast_beats_baselines,
    "promotion_gate_refuses_degraded": check_promotion_gate_refuses_degraded,
    "api_reproduction_and_latency": check_api_reproduction_and_latency,
    "stream_exactly_once": check_stream_exactly_once,
    "late_restatement": check_late_restatement,
    "report_reconciles": check_report_reconciles,
    "ranked_list_rule_fidelity": check_ranked_list_rule_fidelity,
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
    print(f"Frozen SPO eval ({data['version']}, frozen "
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
