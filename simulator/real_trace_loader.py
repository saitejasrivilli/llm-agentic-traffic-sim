"""
real_trace_loader.py
──────────────────────────────────────────────────────────────────
Loads real LLM serving request traces from HuggingFace datasets.

Primary source : lmsys/lmsys-chat-1m  (1M real LLM conversations)
Fallback       : anon8231489123/ShareGPT_Vicuna_unfiltered
Final fallback : synthetic log-normal with fitted parameters

Returns an (N, 3) float array: [token_len, tool_calls_proxy, inter_arrival_ms]
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Token-length estimator  (word-count × 1.35 ≈ GPT-2 tokenizer, ±10%)
# ─────────────────────────────────────────────────────────────────────────────

def _approx_tokens(text: str) -> int:
    return max(1, int(len(re.findall(r"\S+", text)) * 1.35))


def _conv_total_tokens(conv) -> Optional[int]:
    """Extract total prompt+response token length from a conversation object."""
    if isinstance(conv, list):
        parts = conv
    elif isinstance(conv, dict):
        parts = conv.get("conversations", conv.get("messages", []))
    else:
        return None

    total = 0
    for turn in parts:
        val = turn.get("value", turn.get("content", ""))
        if isinstance(val, str):
            total += _approx_tokens(val)
    return total if total > 0 else None


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loaders
# ─────────────────────────────────────────────────────────────────────────────

def _extract_from_hf_dataset(ds, conv_key: str, n: int, name: str):
    lengths, tool_proxies = [], []
    for ex in ds:
        if not isinstance(ex, dict):
            continue
        conv = ex.get(conv_key, [])
        if not isinstance(conv, list):
            continue
        tl = _conv_total_tokens(conv)
        if tl and 32 <= tl <= 8192:
            lengths.append(tl)
            tool_proxies.append(max(0, len(conv) // 2 - 1))
        if len(lengths) >= n:
            break
    if len(lengths) >= 100:
        print(f"  [real_trace_loader] Loaded {len(lengths)} {name} samples.")
        return np.array(lengths[:n], dtype=float), np.array(tool_proxies[:n], dtype=float)
    return None


def _load_openhermes(n: int, cache_dir: str) -> Optional[np.ndarray]:
    """teknium/OpenHermes-2.5 — 1M GPT-4 conversations, no auth needed."""
    try:
        from datasets import load_dataset
        print("  [real_trace_loader] Loading teknium/OpenHermes-2.5 …", flush=True)
        ds = load_dataset(
            "teknium/OpenHermes-2.5",
            split="train",
            streaming=True,
            cache_dir=cache_dir,
        )
        return _extract_from_hf_dataset(ds, "conversations", n, "OpenHermes-2.5")
    except Exception as e:
        print(f"  [real_trace_loader] OpenHermes-2.5 failed: {e}")
    return None


def _load_lmsys_chat_1m(n: int, cache_dir: str) -> Optional[np.ndarray]:
    """lmsys/lmsys-chat-1m — gated, requires HF token."""
    try:
        from datasets import load_dataset
        print("  [real_trace_loader] Loading lmsys/lmsys-chat-1m …", flush=True)
        ds = load_dataset(
            "lmsys/lmsys-chat-1m",
            split="train",
            streaming=True,
            cache_dir=cache_dir,
            trust_remote_code=False,
        )
        return _extract_from_hf_dataset(ds, "conversation", n, "lmsys-chat-1m")
    except Exception as e:
        print(f"  [real_trace_loader] lmsys-chat-1m failed: {e}")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Poisson arrival-time generator given a sequence of lengths
# ─────────────────────────────────────────────────────────────────────────────

def _make_arrivals(n: int, lam_rps: float, seed: int = 0) -> np.ndarray:
    """Generate inter-arrival times (ms) for a Poisson process at lam_rps req/s."""
    rng = np.random.default_rng(seed)
    return rng.exponential(1000.0 / lam_rps, n)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_real_traces(
    n: int = 10_000,
    lam_rps: float = 10.0,
    cache_dir: str = "/storage/gxg8313/saiteja/.cache/hf_datasets",
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """
    Returns (traces, meta) where:
      traces : float array [N, 3]  — [token_len, tool_call_proxy, inter_arrival_ms]
      meta   : dict with source, n, fitted_lognormal_params
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    result = _load_openhermes(n, cache_dir)
    source = "OpenHermes-2.5"
    if result is None:
        result = _load_lmsys_chat_1m(n, cache_dir)
        source = "lmsys-chat-1m"

    if result is not None:
        lengths, tool_proxies = result
    else:
        print("  [real_trace_loader] All HF sources failed — using synthetic fallback.")
        source = "synthetic-lognormal"
        rng = np.random.default_rng(seed)
        lengths = np.clip(rng.lognormal(6.0, 0.8, n), 32, 8192).astype(float)
        tool_proxies = rng.poisson(1.5, n).astype(float)

    lengths = lengths[:n]
    tool_proxies = tool_proxies[:n]
    iat_ms = _make_arrivals(len(lengths), lam_rps, seed)

    # Fit log-normal to measured lengths
    from scipy.stats import lognorm
    shape, loc, scale = lognorm.fit(lengths, floc=0)
    mu_fit    = math.log(scale)
    sigma_fit = shape

    traces = np.column_stack([lengths, tool_proxies, iat_ms])

    meta = {
        "source"          : source,
        "n"               : len(lengths),
        "mean_token_len"  : round(float(lengths.mean()), 1),
        "p50_token_len"   : round(float(np.percentile(lengths, 50)), 1),
        "p99_token_len"   : round(float(np.percentile(lengths, 99)), 1),
        "fitted_lognormal": {
            "mu"   : round(mu_fit, 4),
            "sigma": round(sigma_fit, 4),
        },
    }
    return traces, meta
