"""
M/M/c queue model for LLM serving traffic.

Models a GPU cluster as an M/M/c queue:
  - M  : Poisson arrivals (memoryless inter-arrival times)
  - M  : Exponential service times (memoryless GPU processing)
  - c  : number of GPUs (parallel servers)

Key formulas implemented:
  - Erlang-C : P(request must wait) = C(c, a)
  - Little's Law : L = λW  (validated by simulation)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RequestRecord:
    arrival_time: float
    wait_s: float       # time spent queued before service starts
    service_s: float    # actual GPU processing time
    sojourn_s: float    # wait_s + service_s  (Little's Law W)
    queue_depth: int    # number of busy servers at moment of arrival


@dataclass
class SimResult:
    requests: List[RequestRecord]
    utilization: float       # rho = lambda / (c * mu)
    throughput_req_s: float  # measured requests / simulated time


# ─────────────────────────────────────────────────────────────────────────────
# Erlang-C formula
# ─────────────────────────────────────────────────────────────────────────────

def erlang_c(c: int, rho: float) -> float:
    """
    Erlang-C formula: probability that an arriving request must wait.

    C(c, a) = [ (a^c / c!) * (c*mu / (c*mu - lambda)) ] /
              [ sum_{k=0}^{c-1} a^k/k!  +  (a^c / c!) * (c*mu / (c*mu - lambda)) ]

    where a = lambda/mu (offered load per server), rho = a/c.

    Implemented via Erlang-B recursion (numerically stable):
      B(0)   = 1
      B(n,a) = (a/n * B(n-1,a)) / (1 + a/n * B(n-1,a))
      C(c,a) = B(c,a) / (1 - rho*(1-B(c,a)))
    """
    if rho >= 1.0:
        return 1.0  # queue is unstable; all requests wait

    a = c * rho  # total offered load (Erlangs)

    # Erlang-B via recursive formula (avoids factorial overflow)
    erlang_b_inv = 1.0
    for k in range(1, c + 1):
        erlang_b_inv = 1.0 + erlang_b_inv * k / a

    erlang_b = 1.0 / erlang_b_inv
    ec = erlang_b / (1.0 - rho * (1.0 - erlang_b))
    return min(ec, 1.0)


def mean_queue_length_theory(c: int, lam: float, mu: float) -> float:
    """
    Theoretical mean number of requests in the M/M/c system (Little's Law L).

    L = Lq + lambda/mu
    Lq = C(c,rho) * rho / (1-rho)    [mean queue length — waiting only]
    """
    rho = lam / (c * mu)
    if rho >= 1.0:
        return float("inf")
    ec  = erlang_c(c, rho)
    Lq  = ec * rho / (1.0 - rho)
    return Lq + lam / mu


# ─────────────────────────────────────────────────────────────────────────────
# Discrete-event simulation
# ─────────────────────────────────────────────────────────────────────────────

def simulate_mmc_queue(
    lam: float,
    mu: float,
    c: int,
    n_requests: int = 2000,
    seed: int = 42,
) -> SimResult:
    """
    Simulate an M/M/c queue via discrete-event simulation.

    Args:
        lam         : arrival rate (requests / second)
        mu          : service rate (requests / second) per GPU
        c           : number of GPUs
        n_requests  : total requests to simulate
        seed        : RNG seed for reproducibility

    Returns:
        SimResult with per-request records, utilization, throughput.
    """
    rng = random.Random(seed)
    inter_arrival = lambda: rng.expovariate(lam)
    service_time  = lambda: rng.expovariate(mu)

    # Track when each server (GPU) becomes free
    server_free_at = [0.0] * c

    # First pass: compute all (arrival, service_start, service_end) tuples
    raw: list[tuple[float, float, float]] = []
    t = 0.0
    for _ in range(n_requests):
        t += inter_arrival()
        arrival       = t
        earliest_idx  = min(range(c), key=lambda i: server_free_at[i])
        service_start = max(server_free_at[earliest_idx], arrival)
        svc           = service_time()
        service_end   = service_start + svc
        server_free_at[earliest_idx] = service_end
        raw.append((arrival, service_start, service_end))

    # Second pass: O(n log n) PASTA queue-depth via sweep line.
    # By PASTA, the mean number seen by Poisson arrivals = time-average L.
    # Request j is "in system" at arrival time t_i iff arr_j <= t_i < end_j.
    #
    # Sweep: merge arrival events (+1) and departure events (-1) sorted by
    # time, processing departures before arrivals at ties (because end_j == t_i
    # means j has left before i observes the system).
    n = len(raw)
    # event: (time, sort_key, delta, request_idx)
    #   sort_key 0 = departure (processed first at ties)
    #   sort_key 1 = arrival
    events: list[tuple[float, int, int, int]] = []
    for i, (arr, _, end) in enumerate(raw):
        events.append((arr, 1, +1, i))   # arrival: count this request
        events.append((end, 0, -1, i))   # departure

    events.sort()

    count = 0
    queue_depths = [0] * n
    for _time, sort_key, delta, idx in events:
        if sort_key == 1:           # arrival: record before incrementing
            queue_depths[idx] = count
        count += delta

    records: List[RequestRecord] = []
    for i, (arrival, service_start, service_end) in enumerate(raw):
        wait = service_start - arrival
        svc  = service_end - service_start
        records.append(RequestRecord(
            arrival_time=arrival,
            wait_s=wait,
            service_s=svc,
            sojourn_s=wait + svc,
            queue_depth=queue_depths[i],
        ))

    span = records[-1].arrival_time - records[0].arrival_time if len(records) > 1 else 1.0
    throughput = (n_requests - 1) / span if span > 0 else 0.0

    return SimResult(
        requests=records,
        utilization=lam / (c * mu),
        throughput_req_s=throughput,
    )
