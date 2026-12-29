"""
=============================================================================
EXPERIMENT E3b: Cap sweep, the best batch cap and the new capacity
=============================================================================
Phase       5 (tuning), scheduling family
Status      STOPPED EARLY (2026-12-29): only cap 32 run; decision = cap 64

QUESTION
    1. Which batch cap (32, 48, 64, 96, or no cap) gives the best experience?
    2. With the best cap, does capacity move past 30 requests/s?

WHY
    E3 showed a cap of 64 turns 30/s from FAIL into PASS: stutters gone,
    typing 2x faster, p99 TTFT up (177 -> 305 ms) but under the 500 ms SLO.
    64 was a first guess. The trade-off:
      lower cap  (32, 48): lighter steps -> faster typing, but more queueing -> higher p99 TTFT
      higher cap (96)    : less queueing, but heavier steps -> stutters may come back
    E3's runs were only ~20 s, at the edge of capacity. These runs last ~30 s
    to check that the queue stays small instead of slowly growing.

HYPOTHESIS
    The best cap is around 48-64. Somewhere between 30 and 35 requests/s even
    the best cap stops passing the SLO (the GPU's real limit).

SERVER (run this file once per profile, in any order)
    default (no cap, 256), seqs32, seqs48, seqs64, seqs96
        ->  ./deploy/serve.sh <profile>

RUNS (random arrivals, fixed lengths 256 in / 128 out, ~30 s each)
    rate30   30 requests/s    900 requests
    rate35   35 requests/s   1050 requests

WHAT TO COMPARE
    SLO pass/fail (p99 TTFT < 500 ms, p99 ITL < 50 ms, done/s keeps up),
    TPOT p50, TTFT p50/p99, and from the server itself (new in runner.py):
    peak running (in the batch) and peak waiting (in the queue)

HOW TO RUN (about 1 minute per profile, plus server restarts)
    for each profile:
        Terminal 1:  Ctrl+C, then ./deploy/serve.sh <profile>
        Terminal 2:  python bench/e3b_cap_sweep.py
    Notebook:    comparison cell with EXPERIMENT = "e3b"

RESULT (2026-12-29, partial)
    cap 32   rate  done/s  in batch  waiting peak/avg   TTFT p50 / p99       TPOT    ITL p99  SLO
             30    24.8      32        133 /  63       2,926 /  5,249 ms   9.7 ms   39 ms   FAIL
             35    25.0      32        284 / 124       6,361 / 11,289 ms   9.7 ms   31 ms   FAIL
    Cap 32 is too small: typing is fast and smooth for users inside the batch,
    but the server can only finish ~25 requests/s, so the queue keeps growing.
    The ceiling matches  users in batch / time per request = 32 / ~1.28 s = ~25/s.

    DECISION: stop the sweep here and use cap 64 (passed 30/s in E3:
    p99 TTFT 305 ms, p99 ITL 44 ms, no stutters, no throughput loss).
    Caps 48 and 96 were not tested; they could be revisited later.
    New baseline for all further experiments: profile `tuned` (cap 64), 30 requests/s.
=============================================================================
"""
from runner import require_server, run

require_server("default", "seqs32", "seqs48", "seqs64", "seqs96")

RUNS = {
    "rate30": ["--request-rate", "30", "--num-prompts", "900"],
    "rate35": ["--request-rate", "35", "--num-prompts", "1050"],
}

for run_name, args in RUNS.items():
    run("e3b", run_name, args)
