"""
Workload profiler: K-means clustering of agentic LLM request traces.

Features per request: [seq_len, tool_calls, inter_arrival_ms]

Identifies distinct workload regimes (e.g. short-interactive,
tool-heavy-agentic, long-context-batch) to inform GPU sizing and
scheduling policy decisions.
"""
from __future__ import annotations

import csv
from typing import Dict, List, Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_traces(path: str) -> np.ndarray:
    """Load request trace CSV → float array [N, 3]: seq_len, tool_calls, inter_arrival_ms."""
    rows: List[List[float]] = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append([
                float(row["seq_len"]),
                float(row["tool_calls"]),
                float(row["inter_arrival_ms"]),
            ])
    return np.array(rows, dtype=float)


def generate_synthetic_traces(n: int = 2000, seed: int = 42) -> np.ndarray:
    """
    Synthetic agentic traces drawn from realistic distributions:
      seq_len         ~ LogNormal(6.0, 0.8), clipped [64, 4096]
      tool_calls      ~ Poisson(1.5)
      inter_arrival   ~ Exponential(mean=100ms)  →  λ = 10 req/s
    """
    rng = np.random.default_rng(seed)
    seq_lens    = np.clip(rng.lognormal(6.0, 0.8, n), 64, 4096).astype(float)
    tool_calls  = rng.poisson(1.5, n).astype(float)
    iat_ms      = rng.exponential(100.0, n)
    return np.column_stack([seq_lens, tool_calls, iat_ms])


# ─────────────────────────────────────────────────────────────────────────────
# Clustering
# ─────────────────────────────────────────────────────────────────────────────

def _label_cluster(center: np.ndarray) -> str:
    """Assign a human-readable name to a cluster centroid."""
    seq_len, tool_calls, iat_ms = center
    if tool_calls > 2.5:
        return "tool-heavy-agentic"
    if seq_len > 1500:
        return "long-context-batch"
    return "short-interactive"


def cluster_workloads(traces: np.ndarray, k: int = 3) -> Dict:
    """
    K-means clustering on StandardScaler-normalized features.

    Returns per-cluster statistics and labels for downstream
    architectural recommendations (e.g. dedicated decode pool
    for long-context-batch cluster).
    """
    scaler = StandardScaler()
    X      = scaler.fit_transform(traces)

    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    centers_orig = scaler.inverse_transform(km.cluster_centers_)

    clusters: Dict[str, Dict] = {}
    for i in range(k):
        mask = labels == i
        data = traces[mask]
        clusters[f"cluster_{i}"] = {
            "size"                  : int(mask.sum()),
            "pct"                   : round(float(mask.mean() * 100), 1),
            "mean_seq_len"          : round(float(data[:, 0].mean()), 1),
            "p99_seq_len"           : round(float(np.percentile(data[:, 0], 99)), 1),
            "mean_tool_calls"       : round(float(data[:, 1].mean()), 2),
            "mean_inter_arrival_ms" : round(float(data[:, 2].mean()), 1),
            "label"                 : _label_cluster(centers_orig[i]),
        }

    return {
        "k"        : k,
        "inertia"  : round(float(km.inertia_), 2),
        "clusters" : clusters,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stats utilities
# ─────────────────────────────────────────────────────────────────────────────

def percentile_stats(values: List[float]) -> Dict:
    a = np.array(values, dtype=float)
    return {
        "p50"  : round(float(np.percentile(a, 50)), 4),
        "p95"  : round(float(np.percentile(a, 95)), 4),
        "p99"  : round(float(np.percentile(a, 99)), 4),
        "mean" : round(float(a.mean()), 4),
        "std"  : round(float(a.std()), 4),
    }
