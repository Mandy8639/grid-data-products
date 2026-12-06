"""Retention-offer A/B worked example (the JD's measurement item).

The dataset embeds a randomised trial: eligible customers (arrears,
an expiring contract, or heavy service contact) were assigned 50/50
to a retention offer. The outcome is 90-day retention (1 - churn).
The analysis is a two-proportion test with a Newcombe interval,
Cohen's h, a pre-stated sample-size plan for a 4pp lift, and the
achieved power at the observed effect.

Whatever the numbers say is what gets reported. The trial was sized
by the book, not by a power calculation, so an inconclusive result
is a plausible and acceptable outcome - and is labelled as one.
"""

from __future__ import annotations

import pandas as pd

from . import stats

PLANNED_MDE = 0.04  # the lift the plan was written for: 4pp retention


def analyze_trial(df: pd.DataFrame) -> dict:
    trial = df[df["offer_eligible"] == 1]
    control = trial[trial["offer_assigned"] == 0]
    treatment = trial[trial["offer_assigned"] == 1]

    def retained(frame: pd.DataFrame) -> tuple[int, int]:
        return (int((frame["churned"] == 0).sum()), int(len(frame)))

    c_ret, c_n = retained(control)
    t_ret, t_n = retained(treatment)
    planned = stats.required_sample_size(c_ret / c_n, PLANNED_MDE)
    analysis = stats.analyze_binary((c_ret, c_n), (t_ret, t_n),
                                    planned_n_per_arm=planned)

    # Segment read (descriptive, not a second hypothesis test): the
    # generator gave the contract-ending segment the larger shift.
    seg = trial[(trial["on_contract"] == 1)
                & (trial["contract_months_remaining"] <= 3)]
    seg_rates = {}
    for arm, label in ((0, "control"), (1, "treatment")):
        frame = seg[seg["offer_assigned"] == arm]
        if len(frame):
            seg_rates[label] = {
                "n": int(len(frame)),
                "retention_rate": round(float((frame["churned"] == 0).mean()), 4),
            }

    return {
        "question": "does a retention offer to at-risk customers "
                    "increase 90-day retention?",
        "population": "eligible customers (arrears >= 1, or >= 3 service "
                      "contacts in 6m, or contract ending within 3 months), "
                      "randomised 50/50",
        "outcome": "retained at 90 days (1 - churned)",
        "planned_mde": PLANNED_MDE,
        "planned_n_per_arm_for_mde": planned,
        **analysis,
        "segment_contract_ending": seg_rates,
        "interpretation": (
            "significant: the interval excludes 0 - the offer's effect "
            "is measurable at this size"
            if analysis["test"]["significant"] else
            "not significant: at this sample size the trial cannot "
            "distinguish the offer's effect from zero; the interval "
            "bounds what the effect could plausibly be, and the "
            "achieved-power figure says how much of a coin flip the "
            "test was. inconclusive, not evidence of no effect."),
    }
