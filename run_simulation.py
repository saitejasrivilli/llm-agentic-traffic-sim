#!/usr/bin/env python3
"""
LLM Agentic Traffic Simulator
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Models a GPU cluster as an M/M/c queue and characterizes agentic LLM
serving traffic using queueing theory and K-means workload clustering.

Usage
─────
  # 1. Build C++ trace generator (once)
  make -C trace_generator

  # 2. Generate request traces
  ./trace_generator/generator 10 2000 data/agentic_traces.csv

  # 3. Run simulation
  python run_simulation.py \\
      --lambda 10 --mu 20 --gpus 2 \\
      --traces data/agentic_traces.csv

  # Run without traces (synthetic data)
  python run_simulation.py --lambda 30 --mu 20 --gpus 2
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

from simulator.traffic_model        import simulate_mmc_queue, erlang_c
from simulator.little_law_validator import validate_little_law
from simulator.workload_profiler    import (
    cluster_workloads,
    generate_synthetic_traces,
    load_traces,
    percentile_stats,
)


# ─────────────────────────────────────────────────────────────────────────────
# Architectural recommendation
# ─────────────────────────────────────────────────────────────────────────────

def arch_recommendation(lam: float, mu: float, c: int) -> str:
    rho = lam / (c * mu)
    if rho >= 1.0:
        needed = math.ceil(lam / (mu * 0.75))
        return (f"UNSTABLE — ρ={rho:.2f} ≥ 1.0: queue grows without bound. "
                f"Need at least {needed} GPU(s) to stabilize.")
    if rho > 0.85:
        needed = math.ceil(lam / (mu * 0.75))
        return (f"SCALE UP — ρ={rho:.0%} > 85% SLO threshold. "
                f"Add {needed - c} GPU(s) (target ρ≈75%).")
    if rho < 0.40:
        safe_c = max(1, math.floor(lam / (mu * 0.75)))
        return (f"OVER-PROVISIONED — ρ={rho:.0%} < 40%. "
                f"Can reduce to {safe_c} GPU(s) at ρ≈75%.")
    return f"OPTIMAL — ρ={rho:.0%} within [40%, 85%] operating band."


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="LLM Agentic Traffic Simulator")
    ap.add_argument("--lambda", dest="lam",       type=float, default=10.0,
                    help="Arrival rate λ (requests/sec)")
    ap.add_argument("--mu",                        type=float, default=20.0,
                    help="Service rate μ per GPU (requests/sec)")
    ap.add_argument("--gpus",                      type=int,   default=2,
                    help="Number of GPU servers (M/M/c value of c)")
    ap.add_argument("--n-requests",                type=int,   default=2000,
                    help="Number of requests to simulate")
    ap.add_argument("--traces",                    type=str,   default=None,
                    help="Path to CSV trace file (omit to use synthetic data)")
    ap.add_argument("--k-clusters",                type=int,   default=3,
                    help="Number of K-means workload clusters")
    ap.add_argument("--out",                       type=str,
                    default="results/simulation_results.json")
    args = ap.parse_args()

    rho = args.lam / (args.gpus * args.mu)

    print(f"\n{'━'*62}")
    print(f"  LLM Agentic Traffic Simulator  (M/M/{args.gpus} queue)")
    print(f"  λ={args.lam} req/s  |  μ={args.mu} req/s/GPU  |  c={args.gpus} GPUs")
    print(f"  ρ = λ/(c·μ) = {rho:.3f}  ({'stable' if rho < 1 else 'UNSTABLE'})")
    print(f"{'━'*62}\n")

    # ── 1. M/M/c discrete-event simulation ────────────────────────────────
    print("[ 1/4 ]  M/M/c discrete-event simulation ...")
    sim     = simulate_mmc_queue(args.lam, args.mu, args.gpus, args.n_requests)
    sojourn = [r.sojourn_s for r in sim.requests]
    waits   = [r.wait_s    for r in sim.requests]

    soj_stats  = percentile_stats(sojourn)
    wait_stats = percentile_stats(waits)

    print(f"  Utilization ρ            : {sim.utilization:.2%}")
    print(f"  Throughput               : {sim.throughput_req_s:.2f} req/s")
    print(f"  Sojourn time  p50/p99    : {soj_stats['p50']:.3f}s / {soj_stats['p99']:.3f}s")
    print(f"  Queue wait    p50/p99    : {wait_stats['p50']:.3f}s / {wait_stats['p99']:.3f}s")

    # ── 2. Erlang-C formula ───────────────────────────────────────────────
    print("\n[ 2/4 ]  Erlang-C: P(request must wait) ...")
    if rho < 1.0:
        p_wait = erlang_c(args.gpus, rho)
        mean_wait = (p_wait / (args.gpus * args.mu * (1.0 - rho))) if rho < 1 else float("inf")
        print(f"  C({args.gpus}, ρ={rho:.3f})           : {p_wait:.4f}  "
              f"({p_wait*100:.1f}% of requests queue)")
        print(f"  Mean wait given queueing : {mean_wait:.4f}s")
    else:
        p_wait    = 1.0
        mean_wait = float("inf")
        print("  ρ ≥ 1 — queue is unstable (infinite backlog predicted)")

    # ── 3. Little's Law validation ─────────────────────────────────────────
    print("\n[ 3/4 ]  Little's Law validation  L = λW ...")
    ll = validate_little_law(args.lam, args.mu, args.gpus, args.n_requests)
    status = "✓ PASSED" if ll["validation_passed"] else "✗ FAILED"
    print(f"  Measured L               : {ll['L_measured']}")
    print(f"  Little's Law  λ·W        : {ll['L_little_law_pred']}  "
          f"(error {ll['little_law_error_pct']}%)  {status}")
    print(f"  M/M/c theoretical L      : {ll['L_theory_mmc']}")

    # ── 4. K-means workload clustering ────────────────────────────────────
    print(f"\n[ 4/4 ]  K-means workload clustering  (k={args.k_clusters}) ...")
    if args.traces:
        traces = load_traces(args.traces)
        print(f"  Loaded {len(traces)} requests from {args.traces}")
    else:
        traces = generate_synthetic_traces(args.n_requests)
        print(f"  Using synthetic agentic traces ({args.n_requests} requests)")

    cluster_results = cluster_workloads(traces, k=args.k_clusters)
    for cid, cd in cluster_results["clusters"].items():
        print(f"  {cid} → '{cd['label']}'  "
              f"{cd['pct']}% of traffic  |  "
              f"seq_len≈{cd['mean_seq_len']:.0f}  |  "
              f"tool_calls≈{cd['mean_tool_calls']:.1f}  |  "
              f"IAT≈{cd['mean_inter_arrival_ms']:.0f}ms")

    # ── Recommendation ─────────────────────────────────────────────────────
    rec = arch_recommendation(args.lam, args.mu, args.gpus)
    print(f"\n{'─'*62}")
    print(f"  RECOMMENDATION: {rec}")
    print(f"{'─'*62}\n")

    # ── Save results ──────────────────────────────────────────────────────
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    output = {
        "config": {
            "lambda": args.lam,
            "mu": args.mu,
            "gpus": args.gpus,
            "n_requests": args.n_requests,
        },
        "simulation": {
            "utilization": sim.utilization,
            "throughput_req_s": sim.throughput_req_s,
            "sojourn_stats": soj_stats,
            "wait_stats": wait_stats,
        },
        "erlang_c": {
            "p_wait": round(p_wait, 4),
            "mean_wait_s": round(mean_wait, 4) if math.isfinite(mean_wait) else None,
        },
        "little_law_validation": ll,
        "workload_clusters": cluster_results,
        "recommendation": rec,
    }
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved → {args.out}")


if __name__ == "__main__":
    main()
