"""Experiment statistics for the retention-offer worked example.

Two-proportion z-test (pooled) with a Newcombe hybrid-score interval
for the difference, Cohen's h, and normal-approximation power - the
same statistics the JD's measurement items name. Guardrails carried
in every result:

- report the interval, not just the p-value;
- an underpowered null is *inconclusive*, not proof of no effect;
- the planned sample size is stated up front, so an interim look is
  visible as one.
"""

from __future__ import annotations

import math

from scipy import stats


def _wilson(successes: int, n: int, alpha: float = 0.05):
    if n == 0:
        return (0.0, 1.0)
    z = float(stats.norm.ppf(1 - alpha / 2))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _newcombe(x_a: int, n_a: int, x_b: int, n_b: int, alpha: float):
    lo_a, hi_a = _wilson(x_a, n_a, alpha)
    lo_b, hi_b = _wilson(x_b, n_b, alpha)
    p_a, p_b = x_a / n_a, x_b / n_b
    diff = p_b - p_a
    lo = diff - math.sqrt((p_b - lo_b) ** 2 + (hi_a - p_a) ** 2)
    hi = diff + math.sqrt((hi_b - p_b) ** 2 + (p_a - lo_a) ** 2)
    return (lo, hi)


def cohens_h(p_a: float, p_b: float) -> float:
    return float(2 * math.asin(math.sqrt(p_b)) - 2 * math.asin(math.sqrt(p_a)))


def required_sample_size(p_base: float, mde: float, alpha: float = 0.05,
                         power: float = 0.8) -> int:
    """Per-arm n to detect an absolute lift of ``mde`` (normal approx)."""
    p1, p2 = p_base, p_base + mde
    p_bar = (p1 + p2) / 2
    z_a = float(stats.norm.ppf(1 - alpha / 2))
    z_b = float(stats.norm.ppf(power))
    num = (z_a * math.sqrt(2 * p_bar * (1 - p_bar))
           + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(math.ceil(num / mde ** 2))


def achieved_power(p_a: float, p_b: float, n_per_arm: int,
                   alpha: float = 0.05) -> float:
    diff = abs(p_b - p_a)
    if diff == 0:
        return round(alpha, 4)
    p_bar = (p_a + p_b) / 2
    se_null = math.sqrt(2 * p_bar * (1 - p_bar) / n_per_arm)
    se_alt = math.sqrt((p_a * (1 - p_a) + p_b * (1 - p_b)) / n_per_arm)
    z_a = float(stats.norm.ppf(1 - alpha / 2))
    return round(float(stats.norm.cdf((diff - z_a * se_null) / se_alt)), 4)


def analyze_binary(control: tuple[int, int], treatment: tuple[int, int],
                   alpha: float = 0.05, planned_n_per_arm=None) -> dict:
    """Two-proportion analysis. Args are (successes, n) per arm."""
    x_a, n_a = control
    x_b, n_b = treatment
    p_a, p_b = x_a / n_a, x_b / n_b
    diff = p_b - p_a
    pooled = (x_a + x_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = diff / se if se > 0 else 0.0
    p_value = float(2 * stats.norm.sf(abs(z)))
    lo, hi = _newcombe(x_a, n_a, x_b, n_b, alpha)
    significant = bool(p_value < alpha)
    warnings = []
    if planned_n_per_arm is not None and min(n_a, n_b) < planned_n_per_arm:
        warnings.append(
            f"underpowered: observed per-arm n ({min(n_a, n_b)}) is below "
            f"the planned {planned_n_per_arm}; the p-value is nominal only")
    if not significant:
        warnings.append(
            "null result: not significant at the stated alpha; without "
            "adequate power this is inconclusive, not proof of no effect")
    return {
        "control": {"successes": x_a, "n": n_a, "rate": round(p_a, 4)},
        "treatment": {"successes": x_b, "n": n_b, "rate": round(p_b, 4)},
        "effect": {"diff": round(diff, 4),
                   "relative_lift": (round(diff / p_a, 4) if p_a else None),
                   "cohens_h": round(cohens_h(p_a, p_b), 4),
                   "ci_diff": [round(lo, 4), round(hi, 4)],
                   "ci_level": 1 - alpha},
        "test": {"name": "two-proportion z-test (pooled)",
                 "statistic": round(float(z), 4),
                 "p_value": round(p_value, 6),
                 "alpha": alpha, "significant": significant},
        "achieved_power_at_observed_effect": achieved_power(
            p_a, p_b, min(n_a, n_b), alpha),
        "warnings": warnings,
    }
