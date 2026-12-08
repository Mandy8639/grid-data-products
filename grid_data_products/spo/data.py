"""Deterministic synthetic data for the SPO analytics layer.

Everything here is synthetic and labelled as such. Three datasets,
all seeded and reproducible:

* ``load_series`` - 60 days of hourly feeder load (9 feeders) with a
  realised temperature series and a noisy temperature *forecast*
  series (the forecast the models are allowed to see; using realised
  temperature as an input would be leakage, so the forecast carries
  its own error, sigma 1.5 C). Days 0-41 are the training window,
  days 42-59 the holdout window - a time split, never a shuffle.
* ``transformer_inspections`` - inspection snapshots every four
  months for the hierarchy's 36 transformers (45 snapshots each,
  1,620 rows).
  The failure label is drawn from a planted logistic driver model
  over age, loading and condition indices, so a classifier has real
  signal to find - and the planted drivers are on the record here,
  not hidden.
* ``stream_delivery`` - one day of AMI meter events (the platform's
  own clean batch) repackaged as a *simulated* stream delivery with
  planted duplicate deliveries and planted late records, plus the
  manifest that says exactly what was planted. The stream is an
  in-process simulation - no Kafka, no broker, nothing external.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta, timezone

import numpy as np

from .. import generate

SEED = 125779  # the Entergy req number; arbitrary but fixed

LOAD_BASE = datetime(2026, 10, 3, 0, 0, tzinfo=timezone.utc)
LOAD_DAYS = 60
TRAIN_DAYS = 42  # days [0, 42) train, [42, 60) holdout

SNAPSHOTS_PER_TRANSFORMER = 45  # every 4 months, 15 years of history
SNAPSHOT_STEP_YEARS = 1.0 / 3.0
RISK_SPLIT_YEAR = 2021.0  # snapshots before this year train, rest holdout
RISK_VALIDATION_YEAR = 2018.5  # fit before, select on [this, split)


def _rng(*parts) -> np.random.Generator:
    digest = hashlib.md5(":".join(str(p) for p in parts).encode()).hexdigest()
    return np.random.default_rng(int(digest[:8], 16))


def feeders() -> list[str]:
    return sorted({r["feeder_id"] for r in generate.grid_hierarchy()})


def transformers() -> list[dict]:
    """One row per transformer: id, feeder, meter count."""
    by_tx: dict[str, dict] = {}
    for r in generate.grid_hierarchy():
        tx = by_tx.setdefault(r["transformer_id"], {
            "transformer_id": r["transformer_id"],
            "feeder_id": r["feeder_id"],
            "substation_id": r["substation_id"],
            "meters": 0,
        })
        tx["meters"] += 1
    return [by_tx[k] for k in sorted(by_tx)]


def _temperature(day: int, hour: int, rng: np.random.Generator) -> float:
    seasonal = 6.5 * math.sin(2 * math.pi * (day - 6) / 41.0)
    diurnal = 4.2 * math.sin(2 * math.pi * (hour - 9) / 24.0)
    return 15.5 + seasonal + diurnal + float(rng.normal(0, 0.8))


def _daily_shape(hour: int) -> float:
    def bump(mu: float, sigma: float, amp: float) -> float:
        return amp * math.exp(-((hour - mu) ** 2) / (2 * sigma**2))

    return 0.72 + bump(8, 2.6, 0.38) + bump(19, 2.8, 0.52) + bump(13, 3.0, 0.10)


def load_series() -> list[dict]:
    """Hourly feeder load for LOAD_DAYS days, one dict per row."""
    rows: list[dict] = []
    for fi, feeder in enumerate(feeders()):
        rng = _rng(SEED, "load", feeder)
        base_kw = 1150.0 + 90.0 * fi
        for d in range(LOAD_DAYS):
            day_start = LOAD_BASE + timedelta(days=d)
            dow = day_start.weekday()
            weekend = 0.93 if dow >= 5 else 1.0
            growth = 1.0 + 0.0016 * d
            for h in range(24):
                temp = _temperature(d, h, rng)
                temp_fc = temp + float(rng.normal(0, 1.5))
                temp_mult = (1.0 + 0.016 * max(0.0, temp - 23.0)
                             + 0.011 * max(0.0, 4.0 - temp))
                noise = 1.0 + float(rng.normal(0, 0.03))
                load = base_kw * _daily_shape(h) * weekend * temp_mult * growth * noise
                ts = day_start + timedelta(hours=h)
                rows.append({
                    "feeder_id": feeder,
                    "ts": ts.isoformat(),
                    "day_index": d,
                    "date": day_start.date().isoformat(),
                    "hour": h,
                    "dow": dow,
                    "is_weekend": int(dow >= 5),
                    "load_kw": round(load, 3),
                    "temp_c": round(temp, 3),
                    "temp_forecast_c": round(temp_fc, 3),
                    "split": "train" if d < TRAIN_DAYS else "holdout",
                })
    return rows


def transformer_inspections() -> list[dict]:
    """Inspection snapshots (every 4 months) with a planted failure model.

    Label: failed within 12 months of the snapshot, drawn from
    sigmoid(-6.55 + 0.095*age + 0.030*(load_pct-70) + 2.0*dga
    + 1.0*pd + insulation_effect). The coefficients are the planted
    ground truth. Two signal sources are deliberately *independent
    of age*: the dissolved-gas and partial-discharge indices carry
    their own noise, and each transformer has a fixed insulation
    class (poor / standard / good, effect +0.85 / 0 / -0.85) drawn
    once per unit - visible in the record, and it also shifts the
    unit's DGA and moisture baselines. A model that only learns age
    cannot see any of that, which is the point: the age-only
    baseline is on the record to prove the comparison happened.
    """
    rows: list[dict] = []
    for tx in transformers():
        rng = _rng(SEED, "tx", tx["transformer_id"])
        base_age = float(rng.uniform(2.0, 22.0))
        load_drift = float(rng.uniform(0.2, 0.9))
        insulation = str(rng.choice(
            ["poor", "standard", "good"], p=[0.3, 0.4, 0.3]))
        ins_effect = {"poor": 0.85, "standard": 0.0, "good": -0.85}[insulation]
        ins_code = {"poor": 1, "standard": 0, "good": -1}[insulation]
        dga_shift = {"poor": 0.10, "standard": 0.0, "good": -0.06}[insulation]
        for k in range(SNAPSHOTS_PER_TRANSFORMER):
            age = base_age + SNAPSHOT_STEP_YEARS * k
            year = 2011.5 + SNAPSHOT_STEP_YEARS * k
            load_pct = float(np.clip(
                52.0 + 1.1 * age + load_drift * (SNAPSHOT_STEP_YEARS * k)
                + rng.normal(0, 4.0), 30.0, 118.0))
            dga = float(np.clip(
                0.15 + dga_shift + 0.016 * age
                + 0.004 * max(0.0, load_pct - 80.0)
                + rng.normal(0, 0.18), 0.0, 1.6))
            moisture = float(np.clip(
                8.0 + (4.0 if insulation == "poor" else 0.0)
                + 0.7 * age + rng.normal(0, 2.0), 2.0, 45.0))
            pd_level = float(np.clip(
                0.10 + 0.020 * age + rng.normal(0, 0.16), 0.0, 2.0))
            overloads = int(max(0, round(rng.normal(load_pct / 22.0, 1.2))))
            logit = (-6.55 + 0.095 * age + 0.030 * (load_pct - 70.0)
                     + 2.0 * dga + 1.0 * pd_level + ins_effect)
            p_fail = 1.0 / (1.0 + math.exp(-logit))
            rows.append({
                "transformer_id": tx["transformer_id"],
                "feeder_id": tx["feeder_id"],
                "snapshot_index": k,
                "snapshot_year": year,
                "age_years": round(age, 2),
                "peak_load_pct": round(load_pct, 2),
                "dga_index": round(dga, 4),
                "moisture_ppm": round(moisture, 2),
                "pd_level": round(pd_level, 4),
                "insulation_class": insulation,
                "insulation_class_code": ins_code,
                "overload_events_12m": overloads,
                "failed_within_12m": int(rng.random() < p_fail),
                "split": "train" if year < RISK_SPLIT_YEAR else "holdout",
            })
    return rows


def latest_inspections(rows: list[dict]) -> list[dict]:
    """The most recent snapshot per transformer (serving-time view)."""
    latest: dict[str, dict] = {}
    for r in rows:
        cur = latest.get(r["transformer_id"])
        if cur is None or r["snapshot_index"] > cur["snapshot_index"]:
            latest[r["transformer_id"]] = r
    return [latest[k] for k in sorted(latest)]


# -- simulated AMI stream ---------------------------------------------------

DUPLICATE_EVERY = 30   # every 30th on-time event is delivered twice
LATE_COUNT = 25        # base events from hours 0-5 delivered after close


def base_stream_events() -> list[dict]:
    """The clean day's AMI readings as stream events (5,184)."""
    feeder_of = {r["meter_id"]: r["feeder_id"] for r in generate.grid_hierarchy()}
    events = []
    for row in generate.batch_clean()["meter_readings"]:
        hour = datetime.fromisoformat(row["interval_start"]).hour
        events.append({
            "event_id": f"EVT-{row['meter_id']}-{hour:02d}",
            "meter_id": row["meter_id"],
            "feeder_id": feeder_of[row["meter_id"]],
            "interval_start": row["interval_start"],
            "kwh": row["kwh"],
        })
    events.sort(key=lambda e: (e["interval_start"], e["event_id"]))
    return events


def stream_delivery() -> tuple[list[dict], dict]:
    """Delivery order + planted-defect manifest for the simulated stream.

    Delivery plan: all on-time events in timestamp order, with each
    duplicate copy injected immediately after its original; then the
    watermark advances past hour 5; then the planted late events
    arrive (they are *new* records for already-closed intervals, so
    each must restate its aggregate). Returns (events, manifest) -
    the processor is driven by the caller, which advances the
    watermark between the two phases using ``manifest`` counts.
    """
    base = base_stream_events()
    late_ids = {e["event_id"] for e in base
                if datetime.fromisoformat(e["interval_start"]).hour <= 5}
    late_sample = sorted(late_ids)[:: max(1, len(late_ids) // LATE_COUNT)][:LATE_COUNT]
    late_set = set(late_sample)
    on_time = [e for e in base if e["event_id"] not in late_set]
    delivery: list[dict] = []
    duplicates = 0
    for i, e in enumerate(on_time):
        delivery.append(e)
        if (i + 1) % DUPLICATE_EVERY == 0:
            delivery.append(dict(e))
            duplicates += 1
    late_events = [e for e in base if e["event_id"] in late_set]
    manifest = {
        "base_events": len(base),
        "duplicate_deliveries": duplicates,
        "late_event_ids": [e["event_id"] for e in late_events],
        "late_events": len(late_events),
        "on_time_deliveries": len(delivery),
        "total_deliveries": len(delivery) + len(late_events),
        "watermark_after_first_phase": "2026-11-30T05:00:00+00:00",
    }
    return delivery + late_events, manifest


def fingerprint(rows: list[dict]) -> str:
    import json as _json
    blob = _json.dumps(rows, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()
