"""
dist_fitting.py
──────────────────────────────────────────────────────────────────
MLE distribution fitting for LLM serving request lengths.

Fits log-normal, Pareto, and exponential to a length vector,
computes goodness-of-fit (KS test), and returns ranked results
with KDE-smoothed empirical CDF for plot generation.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats


# ─────────────────────────────────────────────────────────────────────────────
# Distributions to fit
# ─────────────────────────────────────────────────────────────────────────────

_DIST_REGISTRY = [
    ("lognormal", stats.lognorm),
    ("pareto",    stats.pareto),
    ("gamma",     stats.gamma),
    ("weibull",   stats.weibull_min),
]


def fit_distributions(lengths: np.ndarray) -> List[Dict]:
    """
    Fit multiple distributions to `lengths` via MLE.

    Returns list of dicts sorted by KS statistic (ascending = better fit):
        dist_name, params, ks_stat, ks_pvalue, aic
    """
    results = []
    for name, dist in _DIST_REGISTRY:
        try:
            params = dist.fit(lengths, floc=0)
            ks_stat, ks_p = stats.kstest(lengths, dist.cdf, args=params)
            # AIC = 2k - 2 ln(L)
            log_ll = np.sum(dist.logpdf(lengths, *params))
            aic    = 2 * len(params) - 2 * log_ll
            results.append({
                "dist"    : name,
                "params"  : {f"p{i}": round(p, 6) for i, p in enumerate(params)},
                "ks_stat" : round(float(ks_stat), 6),
                "ks_pval" : round(float(ks_p), 6),
                "aic"     : round(float(aic), 2),
            })
        except Exception:
            pass
    results.sort(key=lambda x: x["ks_stat"])
    return results


def lognormal_params(lengths: np.ndarray) -> Tuple[float, float]:
    """Return (mu, sigma) MLE fit of log-normal to lengths."""
    shape, loc, scale = stats.lognorm.fit(lengths, floc=0)
    return math.log(scale), shape


def percentile_table(lengths: np.ndarray) -> Dict:
    pcts = [10, 25, 50, 75, 90, 95, 99, 99.9]
    return {f"p{int(p)}": round(float(np.percentile(lengths, p)), 1) for p in pcts}


def empirical_cdf(lengths: np.ndarray, n_points: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """Return (x, cdf) arrays for plotting."""
    sorted_l = np.sort(lengths)
    x = np.linspace(sorted_l[0], sorted_l[-1], n_points)
    cdf = np.searchsorted(sorted_l, x, side="right") / len(sorted_l)
    return x, cdf
