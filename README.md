# LLM Agentic Traffic Simulator

Models a GPU serving cluster as an **M/M/c queue** and characterizes agentic LLM workloads
using queueing theory (Erlang-C, Little's Law) and K-means clustering.
Includes a C++ Poisson-process trace generator and a Python discrete-event simulator.

## Motivation

Agentic LLM workloads — ReAct loops, tool-use pipelines, Planner→Executor→Critic
orchestration — have irregular traffic patterns unlike batch inference. Understanding
their arrival statistics and resource requirements requires a principled queueing model,
not just benchmark throughput numbers.

## Architecture

```
trace_generator/generator.cpp        C++ Poisson trace generator (log-normal seq_len)
simulator/traffic_model.py           M/M/c discrete-event simulation + Erlang-C
simulator/little_law_validator.py    Validates L = λW against theory (PASTA property)
simulator/workload_profiler.py       K-means clustering on [seq_len, tool_calls, IAT]
run_simulation.py                    End-to-end 4-phase pipeline
analyze_workloads.py                 Standalone workload characterization
```

## Key Formulas

### Erlang-C — probability a request must wait

```
        (a^c / c!) · (cμ / (cμ − λ))
C(c,a) = ────────────────────────────────────────────────────
         Σ_{k=0}^{c-1} a^k/k!  +  (a^c / c!) · (cμ / (cμ − λ))
```

where `a = λ/μ` (offered load per server), `ρ = λ/(c·μ)` (utilization).

### Little's Law — L = λW

- **L** : mean number of requests in system (waiting + in service)
- **λ** : arrival rate (req/s)
- **W** : mean sojourn time = wait + service

The simulator validates this by independently measuring L from per-request
queue-depth samples (using the PASTA property: Poisson arrivals see time averages)
and comparing against λ·W.

### M/M/c mean queue length

```
L  = Lq + λ/μ
Lq = C(c,ρ) · ρ / (1 − ρ)     (mean requests waiting, not in service)
```

## Quick Start

```bash
# Build C++ trace generator
make -C trace_generator

# Generate 2000 agentic request traces at λ=10 req/s
./trace_generator/generator 10 2000 data/agentic_traces.csv

# Run full simulation (2 GPUs, μ=20 req/s/GPU, λ=30 req/s)
pip install -r requirements.txt
python run_simulation.py --lambda 30 --mu 20 --gpus 2 --n-requests 5000
```

## Sample Output

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  LLM Agentic Traffic Simulator  (M/M/2 queue)
  λ=30.0 req/s  |  μ=20.0 req/s/GPU  |  c=2 GPUs
  ρ = λ/(c·μ) = 0.750  (stable)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[ 1/4 ]  M/M/c discrete-event simulation ...
  Utilization ρ            : 75.00%
  Throughput               : 30.01 req/s
  Sojourn time  p50/p99    : 0.081s / 0.396s
  Queue wait    p50/p99    : 0.021s / 0.341s

[ 2/4 ]  Erlang-C: P(request must wait) ...
  C(2, ρ=0.750)           : 0.6429  (64.3% of requests queue)
  Mean wait given queueing : 0.0643s

[ 3/4 ]  Little's Law validation  L = λW ...
  Measured L               : 3.1612
  Little's Law  λ·W        : 3.1799  (error 0.59%)  ✓ PASSED
  M/M/c theoretical L      : 3.4286

[ 4/4 ]  K-means workload clustering  (k=3) ...
  cluster_0 → 'short-interactive'   50.7%  |  seq_len≈418   |  tool_calls≈0.6  |  IAT≈101ms
  cluster_1 → 'long-context-batch'   8.7%  |  seq_len≈1805  |  tool_calls≈1.4  |  IAT≈102ms
  cluster_2 → 'tool-heavy-agentic'  40.6%  |  seq_len≈434   |  tool_calls≈2.6  |  IAT≈102ms

  RECOMMENDATION: OPTIMAL — ρ=75% within [40%, 85%] operating band.
```

## Workload Clustering

The K-means stage clusters requests on three features:
`[seq_len, tool_calls, inter_arrival_ms]`

| Cluster | Profile | Traffic share |
|---------|---------|--------------|
| short-interactive | Short prompts, few tools, bursty | ~51% |
| long-context-batch | Long context, multi-turn | ~9% |
| tool-heavy-agentic | ReAct/tool loops, high tool-call count | ~41% |

The clustering informs which workload class dominates tail latency, guiding
disaggregated serving decisions (prefill-heavy vs. decode-heavy allocation).

## C++ Trace Generator

```bash
# Usage: ./generator <lambda> <n_requests> <output_csv>
./trace_generator/generator 10 2000 data/traces.csv
```

Generates Poisson arrivals with:
- **seq_len**: log-normal (μ=6.0, σ=0.8), clipped to [64, 4096]
- **tool_calls**: Poisson(1.5)
- **inter_arrival_ms**: Exponential(1000/λ ms)

## Architectural Recommendations

| ρ range | Decision |
|---------|----------|
| ρ ≥ 1.0 | Unstable — add GPUs immediately |
| ρ > 85% | Scale up (above SLO threshold) |
| 40–85% | Optimal operating band |
| ρ < 40% | Over-provisioned — consolidate |

## Tech Stack

- Python 3.10+, NumPy, scikit-learn
- C++17 (g++, `-O2`)
- M/M/c queueing theory (Erlang-B recursion, Little's Law)
- K-means with StandardScaler normalization
