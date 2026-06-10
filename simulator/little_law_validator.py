"""
Little's Law validator: L = λW

Little's Law states that for any stable queueing system:
  L = λ * W
where:
  L = mean number of requests in the system (measured directly)
  λ = throughput (requests per second)
  W = mean sojourn time (time each request spends in system)

This module runs a simulation and verifies that the measured L
matches both the Little's Law prediction (λW) and the M/M/c
theoretical value, bounding simulation error.
"""
from __future__ import annotations

from typing import Dict
import numpy as np

from simulator.traffic_model import (
    simulate_mmc_queue,
    mean_queue_length_theory,
)


def validate_little_law(
    lam: float,
    mu: float,
    c: int,
    n_requests: int = 2000,
    seed: int = 42,
) -> Dict:
    """
    Simulate M/M/c and validate L = λW against theory.

    Returns a dict with measured, predicted, and theoretical values
    plus a percentage error showing how closely the simulation matches
    Little's Law.
    """
    result = simulate_mmc_queue(lam, mu, c, n_requests, seed)

    sojourn_times = [r.sojourn_s for r in result.requests]
    queue_depths  = [r.queue_depth for r in result.requests]

    W           = float(np.mean(sojourn_times))   # mean sojourn time
    L_measured  = float(np.mean(queue_depths))    # mean system occupancy
    L_little    = lam * W                          # Little's Law prediction
    L_theory    = mean_queue_length_theory(c, lam, mu)

    little_law_error_pct = (
        abs(L_measured - L_little) / max(L_little, 1e-9) * 100
    )

    return {
        "lambda_req_s"          : lam,
        "mu_req_s_per_gpu"      : mu,
        "c_gpus"                : c,
        "utilization_rho"       : round(result.utilization, 4),
        "W_mean_sojourn_s"      : round(W, 4),
        "L_measured"            : round(L_measured, 4),
        "L_little_law_pred"     : round(L_little, 4),
        "L_theory_mmc"          : round(L_theory, 4),
        "little_law_error_pct"  : round(little_law_error_pct, 2),
        "validation_passed"     : little_law_error_pct < 5.0,
    }
