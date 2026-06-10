#!/usr/bin/env python3
"""
LLM Agentic Traffic Simulator
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Models a GPU cluster as an M/M/c queue and characterizes agentic LLM
serving traffic using queueing theory, K-means workload clustering,
and MLE distribution fitting on real or synthetic request traces.

Usage
─────
  # Real traces from HuggingFace (lmsys-chat-1m or ShareGPT)
  python run_simulation.py --real-traces --n-requests 50000

  # Synthetic traces (no HF download needed)
  python run_simulation.py --lambda 30 --mu 20 --gpus 2 --n-requests 50000

  # Generate plots after simulation
  python visualize.py --results results/simulation_results.json \\
                      --traces  data/real_traces.npy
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
from simulator.dist_fitting import (
    fit_distributions,
    lognormal_params,
    percentile_table,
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
    ap.add_argument("--lambda", dest="lam",       type=float, default=30.0,
                    help="Arrival rate λ (requests/sec)")
    ap.add_argument("--mu",                        type=float, default=20.0,
                    help="Service rate μ per GPU (requests/sec)")
    ap.add_argument("--gpus",                      type=int,   default=2,
                    help="Number of GPU servers (M/M/c value of c)")
    ap.add_argument("--n-requests",                type=int,   default=50_000,
                    help="Number of requests to simulate")
    ap.add_argument("--traces",                    type=str,   default=None,
                    help="Path to CSV trace file")
    ap.add_argument("--real-traces",               action="store_true",
                    help="Load real traces from HuggingFace (lmsys-chat-1m / ShareGPT)")
    ap.add_argument("--k-clusters",                type=int,   default=3,
                    help="Number of K-means workload clusters")
    ap.add_argument("--out",                       type=str,
                    default="results/simulation_results.json")
    ap.add_argument("--save-traces",               type=str,
                    default="data/real_traces.npy",
                    help="Save trace array as .npy for visualize.py")
    ap.add_argument("--no-visualize",              action="store_true",
                    help="Skip running visualize.py after simulation")
    args = ap.parse_args()

    rho = args.lam / (args.gpus * args.mu)

    print(f"\n{'━'*62}")
    print(f"  LLM Agentic Traffic Simulator  (M/M/{args.gpus} queue)")
    print(f"  λ={args.lam} req/s  |  μ={args.mu} req/s/GPU  |  c={args.gpus} GPUs")
    print(f"  ρ = λ/(c·μ) = {rho:.3f}  ({'stable' if rho < 1 else 'UNSTABLE'})")
    print(f"  n_requests = {args.n_requests:,}  (O(n log n) PASTA sweep)")
    print(f"{'━'*62}\n")

    # ── 1. M/M/c discrete-event simulation ────────────────────────────────
    print(f"[ 1/5 ]  M/M/c discrete-event simulation  ({args.n_requests:,} requests)…")
    sim     = simulate_mmc_queue(args.lam, args.mu, args.gpus, args.n_requests)
    sojourn = [r.sojourn_s for r in sim.requests]
    waits   = [r.wait_s    for r in sim.requests]

    soj_stats  = percentile_stats(sojourn)
    wait_stats = percentile_stats(waits)

    print(f"  Utilization ρ            : {sim.utilization:.2%}")
    print(f"  Throughput               : {sim.throughput_req_s:.2f} req/s")
    print(f"  Sojourn time  p50/p99    : {soj_stats['p50']:.4f}s / {soj_stats['p99']:.4f}s")
    print(f"  Queue wait    p50/p99    : {wait_stats['p50']:.4f}s / {wait_stats['p99']:.4f}s")

    # ── 2. Erlang-C formula ───────────────────────────────────────────────
    print("\n[ 2/5 ]  Erlang-C: P(request must wait) ...")
    if rho < 1.0:
        p_wait    = erlang_c(args.gpus, rho)
        mean_wait = p_wait / (args.gpus * args.mu * (1.0 - rho))
        print(f"  C({args.gpus}, ρ={rho:.3f})           : {p_wait:.4f}  "
              f"({p_wait*100:.1f}% of requests queue)")
        print(f"  Mean wait given queueing : {mean_wait:.4f}s")
    else:
        p_wait    = 1.0
        mean_wait = float("inf")
        print("  ρ ≥ 1 — queue is unstable (infinite backlog predicted)")

    # ── 3. Little's Law validation ─────────────────────────────────────────
    print("\n[ 3/5 ]  Little's Law validation  L = λW ...")
    ll = validate_little_law(args.lam, args.mu, args.gpus, args.n_requests)
    status = "✓ PASSED" if ll["validation_passed"] else "✗ FAILED"
    print(f"  Measured L               : {ll['L_measured']}")
    print(f"  Little's Law  λ·W        : {ll['L_little_law_pred']}  "
          f"(error {ll['little_law_error_pct']}%)  {status}")
    print(f"  M/M/c theoretical L      : {ll['L_theory_mmc']}")

    # ── 4. Real/synthetic trace loading + distribution fitting ─────────────
    print(f"\n[ 4/5 ]  Workload characterization + distribution fitting ...")
    trace_meta: dict = {}

    if args.real_traces:
        from simulator.real_trace_loader import load_real_traces
        traces, trace_meta = load_real_traces(
            n=max(args.n_requests, 10_000),
            lam_rps=args.lam,
        )
        print(f"  Source: {trace_meta['source']}")
        print(f"  n={trace_meta['n']}  "
              f"mean_len={trace_meta['mean_token_len']}  "
              f"p99_len={trace_meta['p99_token_len']}  tokens")
        print(f"  Fitted log-normal: μ={trace_meta['fitted_lognormal']['mu']}  "
              f"σ={trace_meta['fitted_lognormal']['sigma']}")
    elif args.traces:
        raw_traces = load_traces(args.traces)
        traces = raw_traces
        print(f"  Loaded {len(traces)} requests from {args.traces}")
    else:
        traces = generate_synthetic_traces(args.n_requests)
        print(f"  Using synthetic traces ({args.n_requests:,} requests)")

    # Save traces for visualize.py
    if args.save_traces:
        pathlib.Path(args.save_traces).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_traces, traces)
        print(f"  Traces saved → {args.save_traces}")

    # Distribution fitting on token lengths
    lengths = traces[:, 0]
    fit_results = fit_distributions(lengths)
    best_fit = fit_results[0]
    ptable   = percentile_table(lengths)

    print(f"\n  Distribution fitting (MLE, KS test):")
    print(f"  {'Distribution':<14}  {'KS stat':>9}  {'KS p-val':>10}  {'AIC':>12}")
    print(f"  {'-'*14}  {'-'*9}  {'-'*10}  {'-'*12}")
    for r in fit_results:
        mark = " ← best" if r is best_fit else ""
        print(f"  {r['dist']:<14}  {r['ks_stat']:>9.6f}  {r['ks_pval']:>10.6f}  "
              f"{r['aic']:>12.1f}{mark}")

    print(f"\n  Token-length percentiles:")
    print(f"  p50={ptable['p50']:.0f}  p75={ptable['p75']:.0f}  "
          f"p90={ptable['p90']:.0f}  p95={ptable['p95']:.0f}  "
          f"p99={ptable['p99']:.0f}  tokens")

    # ── K-means clustering ─────────────────────────────────────────────────
    cluster_results = cluster_workloads(traces, k=args.k_clusters)
    print(f"\n  K-means clustering (k={args.k_clusters}, "
          f"inertia={cluster_results['inertia']:.1f}):")
    for cid, cd in cluster_results["clusters"].items():
        print(f"  {cid} → '{cd['label']}'  "
              f"{cd['pct']:5.1f}% of traffic  |  "
              f"seq_len≈{cd['mean_seq_len']:.0f}  |  "
              f"tool_calls≈{cd['mean_tool_calls']:.1f}  |  "
              f"IAT≈{cd['mean_inter_arrival_ms']:.0f}ms  |  "
              f"p99_seq={cd['p99_seq_len']:.0f}")

    # ── 5. Recommendation ─────────────────────────────────────────────────
    rec = arch_recommendation(args.lam, args.mu, args.gpus)
    print(f"\n[ 5/5 ]  Architectural recommendation")
    print(f"{'─'*62}")
    print(f"  {rec}")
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
            "records": [
                {
                    "arrival_time": r.arrival_time,
                    "wait_s": r.wait_s,
                    "sojourn_s": r.sojourn_s,
                    "queue_depth": r.queue_depth,
                }
                for r in sim.requests[:2000]   # keep first 2K for plots
            ],
        },
        "erlang_c": {
            "p_wait": round(p_wait, 4),
            "mean_wait_s": round(mean_wait, 4) if math.isfinite(mean_wait) else None,
        },
        "little_law_validation": ll,
        "trace_characterization": {
            "source":          trace_meta.get("source", "synthetic"),
            "n":               len(traces),
            "dist_fits":       fit_results,
            "best_fit":        best_fit["dist"],
            "percentiles":     ptable,
        },
        "workload_clusters": cluster_results,
        "recommendation": rec,
    }
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved → {args.out}")

    # ── Auto-visualize ─────────────────────────────────────────────────────
    if not args.no_visualize:
        import subprocess, sys
        print("\nGenerating plots …")
        subprocess.run([
            sys.executable, "visualize.py",
            "--results", args.out,
            "--traces",  args.save_traces,
            "--outdir",  "results/plots",
        ], check=False)


if __name__ == "__main__":
    main()
