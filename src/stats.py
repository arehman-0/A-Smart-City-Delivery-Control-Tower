"""Statistics helpers: mean with a 95% t-interval, Wilson interval for proportions."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as st


def mean_ci(x, conf=0.95):
    """(mean, half_width) of a 95% Student-t confidence interval."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), 0.0
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(len(x)))
    return m, float(st.t.ppf(0.5 + conf / 2, len(x) - 1) * se)


def fmt_ci(x, digits=1):
    m, h = mean_ci(x)
    if not np.isfinite(m):
        return "--"
    return f"{m:.{digits}f} ± {h:.{digits}f}"


def wilson(k, n, conf=0.95):
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = st.norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def fmt_rate(k, n):
    p, lo, hi = wilson(k, n)
    return f"{100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
