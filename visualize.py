#!/usr/bin/env python3
"""
visualize.py
──────────────────────────────────────────────────────────────────
Generates four analysis plots from simulation results.

  1. Token-length CDF — empirical vs best-fit log-normal
  2. K-means cluster scatter — PCA(2D) coloured by cluster
  3. Queue-depth time-series — 500-request window
  4. Latency sweep — P50/P95/P99 sojourn vs utilisation ρ

Usage:
  python visualize.py --results results/simulation_results.json \\
                      --traces  data/real_traces.npy \\
                      --outdir  results/plots/
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from simulator.dist_fitting import fit_distributions, empirical_cdf


# ─────────────────────────────────────────────────────────────────────────────
# 1. Token-length CDF
# ─────────────────────────────────────────────────────────────────────────────

def plot_token_length_cdf(lengths: np.ndarray, outpath: pathlib.Path):
    from scipy.stats import lognorm
    shape, loc, scale = lognorm.fit(lengths, floc=0)

    x_emp, cdf_emp = empirical_cdf(lengths)
    x_fit = np.linspace(lengths.min(), min(lengths.max(), 8000), 1000)
    cdf_fit = lognorm.cdf(x_fit, shape, loc, scale)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x_emp, cdf_emp, lw=2, color="#2196F3", label="Empirical CDF")
    ax.plot(x_fit, cdf_fit, lw=2, ls="--", color="#F44336",
            label=f"Log-normal fit  (μ={np.log(scale):.2f}, σ={shape:.2f})")
    ax.axvline(np.percentile(lengths, 99), ls=":", color="gray",
               label=f"p99 = {np.percentile(lengths, 99):.0f} tokens")
    ax.set_xlabel("Token length", fontsize=11)
    ax.set_ylabel("CDF", fontsize=11)
    ax.set_title("Request Token-Length Distribution", fontsize=13)
    ax.legend(fontsize=9)
    ax.set_xlim(0, min(lengths.max(), 8000))
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  saved → {outpath}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. K-means cluster scatter (PCA 2D)
# ─────────────────────────────────────────────────────────────────────────────

def plot_cluster_scatter(traces: np.ndarray, k: int, outpath: pathlib.Path):
    scaler = StandardScaler()
    X = scaler.fit_transform(traces)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)

    centers_orig = scaler.inverse_transform(km.cluster_centers_)
    cluster_names = []
    for c in centers_orig:
        seq, tool, _ = c
        if tool > 2.5:
            cluster_names.append("tool-heavy-agentic")
        elif seq > 1500:
            cluster_names.append("long-context-batch")
        else:
            cluster_names.append("short-interactive")

    colors = ["#2196F3", "#FF9800", "#4CAF50"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for i in range(k):
        mask = labels == i
        pct  = mask.mean() * 100
        ax.scatter(X2[mask, 0], X2[mask, 1],
                   c=colors[i], s=2, alpha=0.35,
                   label=f"{cluster_names[i]}  ({pct:.1f}%)")
    centers_2d = pca.transform(km.cluster_centers_)
    ax.scatter(centers_2d[:, 0], centers_2d[:, 1],
               c="black", marker="X", s=120, zorder=5, label="Centroids")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=10)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=10)
    ax.set_title("Agentic Workload Clusters (PCA 2D)", fontsize=13)
    ax.legend(fontsize=9, markerscale=4)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  saved → {outpath}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Queue-depth time-series
# ─────────────────────────────────────────────────────────────────────────────

def plot_queue_depth(sim_records: list, outpath: pathlib.Path, window: int = 500):
    records = sim_records[:window]
    t       = [r["arrival_time"] for r in records]
    qdepth  = [r["queue_depth"]  for r in records]

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(t, qdepth, lw=0.8, color="#673AB7", alpha=0.8)
    ax.fill_between(t, qdepth, alpha=0.2, color="#673AB7")
    ax.set_xlabel("Simulation time (s)", fontsize=11)
    ax.set_ylabel("Requests in system", fontsize=11)
    ax.set_title(f"Queue Depth Over Time (first {window} requests)", fontsize=13)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  saved → {outpath}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Latency sweep: P50/P95/P99 vs utilisation ρ
# ─────────────────────────────────────────────────────────────────────────────

def plot_latency_sweep(outpath: pathlib.Path,
                       mu: float = 20.0, c: int = 2, n: int = 3000):
    from simulator.traffic_model import simulate_mmc_queue

    rhos, p50s, p95s, p99s = [], [], [], []
    for rho in np.arange(0.30, 0.97, 0.05):
        lam = rho * c * mu
        sim_result = simulate_mmc_queue(lam, mu, c, n)
        records = sim_result.requests
        sojourn = [r.sojourn_s for r in sim_result.requests]
        rhos.append(rho)
        p50s.append(np.percentile(sojourn, 50))
        p95s.append(np.percentile(sojourn, 95))
        p99s.append(np.percentile(sojourn, 99))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rhos, p50s, "o-", lw=2, label="P50",  color="#2196F3")
    ax.plot(rhos, p95s, "s-", lw=2, label="P95",  color="#FF9800")
    ax.plot(rhos, p99s, "^-", lw=2, label="P99",  color="#F44336")
    ax.axvline(0.75, ls=":", color="gray", label="ρ=0.75 (nominal)")
    ax.set_xlabel("Server utilisation ρ = λ / (c·μ)", fontsize=11)
    ax.set_ylabel("Sojourn time (s)", fontsize=11)
    ax.set_title("P50/P95/P99 Latency vs Load  (M/M/2, μ=20 req/s)", fontsize=13)
    ax.legend(fontsize=9)
    ax.set_xlim(0.25, 0.98)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  saved → {outpath}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/simulation_results.json")
    ap.add_argument("--traces",  default="data/real_traces.npy",
                    help="Path to .npy trace array [N,3]")
    ap.add_argument("--outdir",  default="results/plots")
    args = ap.parse_args()

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with open(args.results) as f:
        sim = json.load(f)

    traces_path = pathlib.Path(args.traces)
    if traces_path.exists():
        traces = np.load(traces_path)
        lengths = traces[:, 0]
        print(f"\n[ 1/4 ]  Token-length CDF  ({len(lengths)} requests)")
        plot_token_length_cdf(lengths, outdir / "token_length_cdf.png")

        print(f"[ 2/4 ]  Cluster scatter plot")
        plot_cluster_scatter(traces, k=3, outpath=outdir / "cluster_scatter.png")
    else:
        print(f"  [skip] traces file not found: {traces_path}")

    records = sim.get("simulation", {}).get("records", [])
    if records:
        print(f"[ 3/4 ]  Queue-depth time-series  ({len(records)} records)")
        plot_queue_depth(records, outdir / "queue_depth.png")
    else:
        print("  [skip] no simulation records in results JSON")

    print(f"[ 4/4 ]  Latency sweep P50/P95/P99 vs ρ")
    plot_latency_sweep(outdir / "latency_vs_load.png")

    print(f"\nAll plots saved to {outdir}/")


if __name__ == "__main__":
    main()
