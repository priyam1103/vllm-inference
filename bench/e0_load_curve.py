"""
=============================================================================
EXPERIMENT E0: Load curve (baseline)
=============================================================================
Phase       4 (load testing)
Status      DONE (2026-12-29); rerun any time to refresh the baseline

QUESTION
    How do throughput and latency change as more users use the server at once?

WHY
    One user tells us nothing about capacity. Each decode step reads all the
    model weights once and shares them with every user in the step, so adding
    users should be almost free at first, then get expensive as the GPU's
    compute fills up. We want to see where that happens on an RTX 3060.

SERVER
    profile `default`          ->  ./deploy/serve.sh default

WORKLOAD
    random prompts, 256 tokens in, 128 tokens out (fixed lengths)
    a fixed number of users at a time ("concurrency"), each starting a new
    request as soon as the previous one finishes

RUNS
    c1      1 user at a time      20 requests
    c8      8 users at a time     80 requests
    c32    32 users at a time    200 requests
    c128  128 users at a time    512 requests

WHAT TO COMPARE
    output throughput (tok/s)   total work done      -> should rise, then flatten
    TTFT p50 / p99              wait for first token -> should stay low, then climb
    TPOT p50                    typing speed         -> should slow down gradually
    ITL p99                     stutters             -> should appear at high load

HOW TO RUN
    Terminal 1:  ./deploy/serve.sh default
    Terminal 2:  python bench/e0_load_curve.py
    Notebook:    compare_plot(*find("e0__*"))

RESULT (first run, before these scripts existed)
    users   tok/s   TTFT p50/p99    TPOT p50   ITL p99
        1     240     15 /   25 ms    4.1 ms      4 ms
        8   1,472     66 /   84 ms    5.0 ms      6 ms
       32   3,760    100 /  265 ms    7.0 ms     40 ms
      128   6,628    284 /  808 ms   16.5 ms     95 ms
    Throughput rises 27x from 1 to 128 users but flattens past ~32.
    At 128 users the SLO (p99 TTFT < 500 ms, p99 ITL < 50 ms) is broken.
    NOTE: the 128-user number was later found to be inflated by the prefix
    cache (same prompts reused from earlier runs). Cold 128-user runs give
    ~5,650 tok/s and p99 TTFT ~1,400 ms. This script uses fresh prompts.
=============================================================================
"""
from runner import require_server, run

require_server("default")

RUNS = {
    "c1":   ["--max-concurrency", "1",   "--num-prompts", "20"],
    "c8":   ["--max-concurrency", "8",   "--num-prompts", "80"],
    "c32":  ["--max-concurrency", "32",  "--num-prompts", "200"],
    "c128": ["--max-concurrency", "128", "--num-prompts", "512"],
}

for run_name, args in RUNS.items():
    run("e0", run_name, args)
