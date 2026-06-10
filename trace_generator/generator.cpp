/**
 * Agentic LLM Request Trace Generator
 *
 * Generates synthetic request arrival traces for LLM serving simulation.
 * Uses a Poisson arrival process (exponentially distributed inter-arrival
 * times) with realistic agentic workload feature distributions.
 *
 * Output CSV schema: seq_len, tool_calls, inter_arrival_ms
 *
 * Build:
 *   g++ -O2 -std=c++17 -o generator generator.cpp
 *
 * Usage:
 *   ./generator <lambda_req_per_s> <n_requests> <output_csv>
 *   ./generator 10 2000 ../data/agentic_traces.csv
 */

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

int main(int argc, char* argv[]) {
    // ── Parameters ─────────────────────────────────────────────────────────
    const double lambda      = argc > 1 ? std::stod(argv[1]) : 10.0;  // req/s
    const int    n_requests  = argc > 2 ? std::stoi(argv[2]) : 2000;
    const std::string outfile = argc > 3 ? argv[3] : "agentic_traces.csv";

    std::mt19937_64 rng(42);

    // Inter-arrival: Exponential(lambda)  →  mean = 1/lambda seconds
    std::exponential_distribution<double> arrival_dist(lambda);

    // seq_len: log-normal matching empirical LLM request lengths
    //   mean ~512 tokens, heavy tail up to 4096
    std::lognormal_distribution<double> seq_len_dist(6.0, 0.8);

    // tool_calls: Poisson(1.5) — realistic for agentic workflows
    //   0 = pure reasoning, 1-2 = tool-augmented, 3+ = heavy tool use
    std::poisson_distribution<int> tool_dist(1.5);

    // ── Write CSV ──────────────────────────────────────────────────────────
    std::ofstream f(outfile);
    if (!f.is_open()) {
        std::cerr << "ERROR: cannot open " << outfile << "\n";
        return 1;
    }

    f << "seq_len,tool_calls,inter_arrival_ms\n";

    int clipped = 0;
    for (int i = 0; i < n_requests; ++i) {
        double iat_ms = arrival_dist(rng) * 1000.0;

        int seq_len = static_cast<int>(seq_len_dist(rng));
        if (seq_len < 64)   { seq_len = 64;   ++clipped; }
        if (seq_len > 4096) { seq_len = 4096; ++clipped; }

        int tool_calls = tool_dist(rng);

        f << seq_len << "," << tool_calls << "," << iat_ms << "\n";
    }

    f.close();

    std::cout << "Generated " << n_requests << " requests"
              << "  (lambda=" << lambda << " req/s"
              << ", " << clipped << " seq_len values clipped to [64,4096])"
              << "\n→ " << outfile << "\n";

    return 0;
}
