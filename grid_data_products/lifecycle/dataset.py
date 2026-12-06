"""Frozen synthetic retail-energy customer dataset (gold product v1).

A seeded generative process over a retail-energy customer book:
tenure, usage, billing, arrears, service contacts, plan type and
contract position go in; two labels come out - ``churned`` (left in
the observation window) and ``upgrade`` (took a premium / smart-plan
add-on) - plus a randomised retention-offer trial embedded in the
same rows for the A/B worked example.

Discipline, mirroring the rest of this repo:

- **Pure standard library.** Generation uses one ``random.Random``
  stream and stdlib math only, so the dataset is byte-identical on
  any machine and any library stack. The file is sha256-locked
  (``lifecycle_data/dataset.sha256``); regeneration is tested.
- **Known ground truth.** The churn logit is built from named drivers
  (arrears, service contacts, contract-end proximity, satisfaction,
  price, autopay, tenure). The explainability eval checks the fitted
  model against these drivers - the model has to find the signal
  that was actually planted.
- **Splits are part of the product.** A stratified 60/20/20
  train/validation/holdout assignment (by churn) is written into the
  ``split`` column at generation time, so the scikit-learn and the
  PySpark ML runs use *identical* splits and their metrics reconcile.
- **The trial is honest.** Eligible customers (arrears, expiring
  contract, or heavy service contact) were randomised 50/50 to a
  retention offer; the offer shifts the churn logit down by a modest,
  segment-dependent amount. Whether that effect is measurable at
  this sample size is for the experiment analysis to say - the
  generator does not guarantee a significant result.

Layout (lakehouse-shaped, like the platform's other gold products)::

    lifecycle_data/dataset/v0001/data.jsonl
    lifecycle_data/dataset.sha256          (hash lock)
    lifecycle_data/dataset/_log.json       (version log)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "lifecycle_data" / "dataset"
DATASET_PATH = DATA_DIR / "v0001" / "data.jsonl"
LOCK_PATH = ROOT / "lifecycle_data" / "dataset.sha256"

SEED = 20261206
N_CUSTOMERS = 6000
VERSION = 1

REGIONS = ["NJ", "NY", "PA", "CT", "MA", "MD", "OH"]
REGION_W = [0.24, 0.22, 0.18, 0.10, 0.10, 0.08, 0.08]
REGION_PRICE = {"NJ": 0.235, "NY": 0.268, "PA": 0.212, "CT": 0.289,
                "MA": 0.274, "MD": 0.221, "OH": 0.198}
PLANS = ["basic", "standard", "premium", "time_of_use"]
PLAN_W = [0.45, 0.30, 0.12, 0.13]
PLAN_PRICE_ADJ = {"basic": 0.0, "standard": 0.008, "premium": 0.021,
                  "time_of_use": -0.006}
PLAN_KWH = {"basic": 760.0, "standard": 880.0, "premium": 1120.0,
            "time_of_use": 940.0}

# Features the models may use. Targets, ids, the split column and the
# trial assignment are deliberately excluded: offer_assigned is a
# post-randomisation treatment, not a customer attribute, and using it
# as a feature would leak the experiment into the model.
NUMERIC = ["tenure_months", "monthly_kwh", "monthly_bill_usd",
           "arrears_count_12m", "late_payments_12m",
           "service_contacts_6m", "outage_hours_12m", "price_per_kwh",
           "contract_months_remaining", "usage_trend_pct",
           "satisfaction_score"]
BINARY = ["has_solar", "has_ev", "autopay", "paperless", "on_contract"]
CATEGORICAL = ["plan_type", "region"]
FEATURES = NUMERIC + BINARY + CATEGORICAL
TARGETS = ["churned", "upgrade"]

SCHEMA = {
    "customer_id": "string", "region": "string", "plan_type": "string",
    "tenure_months": "number", "monthly_kwh": "number",
    "monthly_bill_usd": "number", "has_solar": "number",
    "has_ev": "number", "price_per_kwh": "number",
    "arrears_count_12m": "number", "late_payments_12m": "number",
    "service_contacts_6m": "number", "outage_hours_12m": "number",
    "autopay": "number", "paperless": "number", "on_contract": "number",
    "contract_months_remaining": "number", "usage_trend_pct": "number",
    "satisfaction_score": "number", "churned": "number",
    "upgrade": "number", "offer_eligible": "number",
    "offer_assigned": "number", "split": "string",
}


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    if lam > 12:  # normal approximation, adequate for contact counts
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    threshold = math.exp(-lam)
    k, p = 0, 1.0
    while p > threshold:
        k += 1
        p *= rng.random()
    return k - 1


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def generate_rows(seed: int = SEED, n: int = N_CUSTOMERS) -> list[dict]:
    """Generate the full customer book. Deterministic given the seed."""
    rng = random.Random(seed)
    rows: list[dict] = []
    for i in range(n):
        region = rng.choices(REGIONS, weights=REGION_W)[0]
        plan = rng.choices(PLANS, weights=PLAN_W)[0]
        tenure = min(180, max(1, int(rng.expovariate(1 / 38.0))))
        has_ev = 1 if rng.random() < (0.30 if plan == "premium" else 0.15) else 0
        has_solar = 1 if rng.random() < 0.12 else 0
        kwh = max(120.0, rng.lognormvariate(
            math.log(PLAN_KWH[plan]) + (0.22 if has_ev else 0.0)
            + (0.10 if has_solar else 0.0), 0.42))
        price = REGION_PRICE[region] + PLAN_PRICE_ADJ[plan] + rng.gauss(0, 0.012)
        bill = kwh * price * 1.06 + 11.50  # delivery + fixed charge

        stress = rng.gauss(0, 1)  # latent financial stress
        arrears = min(6, max(0, round(rng.gauss(stress * 1.15, 1.0))))
        late = min(9, max(0, round(arrears * rng.uniform(0.7, 1.5)
                                   + rng.gauss(0, 0.7))))
        outages = rng.gammavariate(2.0, 5.5)
        contacts = _poisson(rng, 0.9 + 0.16 * outages + 0.55 * max(0.0, stress))
        autopay = 1 if rng.random() < 0.66 - 0.13 * stress else 0
        paperless = 1 if rng.random() < 0.57 else 0
        on_contract = 1 if rng.random() < 0.55 else 0
        months_left = rng.randint(0, 24) if on_contract else 0
        trend = rng.gauss(0, 8) + (6.0 if has_ev else 0.0)
        satisfaction = max(1, min(5, round(
            3.6 - 0.16 * outages / 3.0 - 0.22 * contacts
            - 0.30 * max(0.0, stress) + rng.gauss(0, 0.8))))

        # ---- retention-offer trial (randomised among the eligible) ----
        eligible = 1 if (arrears >= 1 or contacts >= 3
                         or (on_contract and months_left <= 3)) else 0
        assigned = rng.randint(0, 1) if eligible else -1

        # ---- churn (the trial treatment shifts the logit) ----
        z = (-2.55
             + 0.52 * arrears
             + 0.26 * contacts
             + (0.85 if (on_contract and months_left <= 2) else 0.0)
             + (0.38 if satisfaction <= 2 else 0.0)
             - (0.30 if satisfaction >= 4 else 0.0)
             - 0.011 * tenure
             + 2.1 * (price - 0.24)
             - 0.48 * autopay
             + 0.016 * min(outages, 30.0)
             + rng.gauss(0, 0.55))
        if assigned == 1:
            z -= 0.55 if (on_contract and months_left <= 3) else 0.25
        churned = 1 if rng.random() < _sigmoid(z) else 0

        # ---- premium / smart-plan upgrade propensity ----
        z2 = (-2.95
              + 0.95 * has_ev
              + 0.55 * math.log(kwh / 800.0)
              + 0.010 * min(tenure, 96)
              + (0.32 if plan == "time_of_use" else 0.0)
              - 0.24 * arrears
              + 0.22 * paperless
              + rng.gauss(0, 0.5))
        upgrade = 1 if rng.random() < _sigmoid(z2) else 0

        rows.append({
            "customer_id": f"CUST-{i + 1:05d}",
            "region": region,
            "plan_type": plan,
            "tenure_months": tenure,
            "monthly_kwh": round(kwh, 1),
            "monthly_bill_usd": round(bill, 2),
            "has_solar": has_solar,
            "has_ev": has_ev,
            "price_per_kwh": round(price, 4),
            "arrears_count_12m": arrears,
            "late_payments_12m": late,
            "service_contacts_6m": contacts,
            "outage_hours_12m": round(outages, 1),
            "autopay": autopay,
            "paperless": paperless,
            "on_contract": on_contract,
            "contract_months_remaining": months_left,
            "usage_trend_pct": round(trend, 2),
            "satisfaction_score": satisfaction,
            "churned": churned,
            "upgrade": upgrade,
            "offer_eligible": eligible,
            "offer_assigned": assigned,
        })

    _assign_splits(rows, rng)
    return rows


def _assign_splits(rows: list[dict], rng: random.Random) -> None:
    """Stratified 60/20/20 split on churn, written into each row."""
    by_class: dict[int, list[int]] = {0: [], 1: []}
    for idx, row in enumerate(rows):
        by_class[row["churned"]].append(idx)
    for idxs in by_class.values():
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(round(0.6 * n))
        n_val = int(round(0.2 * n))
        for j, idx in enumerate(idxs):
            rows[idx]["split"] = ("train" if j < n_train else
                                  "validation" if j < n_train + n_val else
                                  "holdout")


def to_jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()


def sha256_of(rows: list[dict]) -> str:
    return hashlib.sha256(to_jsonl(rows)).hexdigest()


def write_dataset(rows: list[dict] | None = None) -> dict:
    """Write the gold product (versioned file + log + hash lock)."""
    rows = rows if rows is not None else generate_rows()
    payload = to_jsonl(rows)
    digest = hashlib.sha256(payload).hexdigest()
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATASET_PATH.write_bytes(payload)
    log = [{"version": VERSION, "operation": "generate",
            "rows": len(rows), "seed": SEED, "sha256": digest,
            "schema": SCHEMA}]
    (DATA_DIR / "_log.json").write_text(json.dumps(log, indent=1))
    LOCK_PATH.write_text(digest + "\n")
    return {"path": str(DATASET_PATH), "rows": len(rows), "sha256": digest}


def load_rows() -> list[dict]:
    return [json.loads(line) for line in
            DATASET_PATH.read_text().splitlines() if line.strip()]


def check_lock() -> str:
    """Verify the committed dataset against its hash lock."""
    expected = LOCK_PATH.read_text().strip()
    actual = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(
            f"dataset hash lock failed: {actual} != locked {expected}")
    return actual


def generate_shifted_rows(seed: int = 777, n: int = 1500) -> list[dict]:
    """A drifted scoring batch for the monitoring report.

    Same book, harsher season: financial stress shifted up (more
    arrears and service contacts) and prices up ~3 cents. The
    monitoring layer must flag arrears/contacts/price as drifted -
    that is the planted signal it is checked against.
    """
    rng = random.Random(seed)
    rows = []
    base = generate_rows(seed=seed + 1, n=n)
    for row in base:
        r = dict(row)
        stress_bump = rng.choice([0, 1, 1, 2])
        r["arrears_count_12m"] = min(6, r["arrears_count_12m"] + stress_bump)
        r["late_payments_12m"] = min(
            9, r["late_payments_12m"] + (1 if stress_bump else 0))
        r["service_contacts_6m"] = r["service_contacts_6m"] + rng.choice([0, 1, 1])
        r["price_per_kwh"] = round(r["price_per_kwh"] + 0.03, 4)
        r["monthly_bill_usd"] = round(
            r["monthly_kwh"] * r["price_per_kwh"] * 1.06 + 11.50, 2)
        rows.append(r)
    return rows
