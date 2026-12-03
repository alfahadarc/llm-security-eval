"""Cluster bootstrap for ratio metrics (sum of numerators / sum of denominators).

Each cluster (a pair_id, a task, an item pair) is resampled as a unit, with replacement.
Intervals are percentile 95% intervals. All draws come from a seeded numpy generator, so the
same input always gives the same interval.
"""
import numpy as np

N_BOOT = 10_000
SEED = 20261030


def _ratio(num, den):
    """Row-wise sum(num)/sum(den); NaN where the denominator sum is 0."""
    n = num.sum(axis=-1).astype(float)
    d = den.sum(axis=-1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, n / np.where(d > 0, d, 1), np.nan)


def _interval(values, alpha):
    values = values[~np.isnan(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _indices(n_clusters, n_boot, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_clusters, size=(n_boot, n_clusters))


def ratio_ci(num, den, n_boot=N_BOOT, seed=SEED, alpha=0.05):
    """Return (estimate, lo, hi). Estimate is NaN when the total denominator is 0."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    if num.shape != den.shape or num.ndim != 1:
        raise ValueError("num and den must be 1-D arrays of equal length")
    if num.size == 0:
        return float("nan"), float("nan"), float("nan")
    estimate = float(_ratio(num, den)) if den.sum() > 0 else float("nan")
    idx = _indices(num.size, n_boot, seed)
    lo, hi = _interval(_ratio(num[idx], den[idx]), alpha)
    return estimate, lo, hi


def paired_diff_ci(num_a, den_a, num_b, den_b, n_boot=N_BOOT, seed=SEED, alpha=0.05):
    """CI for ratio(a) - ratio(b) when a and b are measured on the same clusters.

    The same resampled clusters are used for both arms. Returns
    (est_a, est_b, diff, lo, hi).
    """
    arrays = [np.asarray(x, dtype=float) for x in (num_a, den_a, num_b, den_b)]
    if len({a.shape for a in arrays}) != 1 or arrays[0].ndim != 1:
        raise ValueError("all four arrays must be 1-D with the same length")
    na, da, nb, db = arrays
    if na.size == 0:
        nan = float("nan")
        return nan, nan, nan, nan, nan
    est_a = float(_ratio(na, da)) if da.sum() > 0 else float("nan")
    est_b = float(_ratio(nb, db)) if db.sum() > 0 else float("nan")
    idx = _indices(na.size, n_boot, seed)
    diffs = _ratio(na[idx], da[idx]) - _ratio(nb[idx], db[idx])
    lo, hi = _interval(diffs, alpha)
    return est_a, est_b, est_a - est_b, lo, hi
