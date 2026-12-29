"""
=============================================================================
EXPERIMENT E3: Batch cap (--max-num-seqs)
=============================================================================
Phase       5 (tuning), scheduling family
Status      DONE (2026-12-29): cap 64 turns 30/s from FAIL into PASS

WHAT THE SETTING IS
    The batch cap is the maximum number of requests the server works on in
    one step. Default: 256. Requests beyond the cap wait in a queue: they have
    not started yet (no prompt processed, no KV cache used) and join the
    batch as soon as a running request finishes.

QUESTION
    At 30 requests/s (just past the server's capacity of ~25/s), does a cap of
    64 turn the experience from FAIL into PASS? What does it cost?

WHY
    In E2b at 30/s, up to ~187 requests were in the system at once. Every one
    of them was in the batch (187 < 256), so every step was heavy: typing
    slowed 3x and stutters appeared. A cap of 64 keeps every step light:
      + users inside the batch type fast, with few stutters
      - users outside wait in the queue before their first token
    Whether total capacity improves depends on whether the GPU does the same
    work more efficiently with smaller batches (it may not: bigger batches
    usually share the weight reads better).

HYPOTHESIS
    With the cap at 64, at 30/s:
      * TPOT and ITL p99 improve (stutters drop)
      * TTFT p99 gets WORSE (time in the queue counts as waiting for the first token)
      * finished requests/s stays about the same or drops slightly
    At 25/s (below capacity) the cap should barely matter.

SERVER (run this file once per profile)
    1st:  profile `default`    (cap 256)  ->  ./deploy/serve.sh default
    2nd:  profile `seqs64`     (cap 64)   ->  ./deploy/serve.sh seqs64

RUNS (random arrivals, fixed lengths 256 in / 128 out, ~20 s each)
    rate25   25 requests/s   500 requests   (control: below capacity)
    rate30   30 requests/s   600 requests   (the test: just past capacity)

WHAT TO COMPARE
    done/s vs sent/s, peak requests in system, TTFT p50/p99, TPOT p50,
    ITL p99, share of gaps > 50 ms, SLO pass/fail

HOW TO RUN
    Terminal 1:  ./deploy/serve.sh default    Terminal 2:  python bench/e3_max_num_seqs.py
    Terminal 1:  ./deploy/serve.sh seqs64     Terminal 2:  python bench/e3_max_num_seqs.py
    Notebook:    comparison cell with EXPERIMENT = "e3"

RESULT (2026-12-29)
    run               done/s  peak in  tok/s   TTFT p50/p99    TPOT p50   ITL p50/p99   gaps>50ms   SLO
    rate25 / default   24.1      79    3,088     42 /  87 ms     9.6 ms    5.8 / 33 ms    0.0%      PASS
    rate25 / seqs64    24.2      69    3,098     43 /  87 ms     9.1 ms    6.0 / 32 ms    0.1%      PASS
    rate30 / default   28.6     175    3,667    100 / 177 ms    28.3 ms   14.3 / 78 ms   20.0%      FAIL
    rate30 / seqs64    28.9     101    3,695     65 / 305 ms    13.5 ms    6.4 / 44 ms    0.1%      PASS

    Hypothesis CONFIRMED, and better than expected:
    * At 25/s the cap changes nothing (as predicted: it rarely kicks in).
    * At 30/s the cap of 64 fixes the stutters (20% -> 0.1% of gaps > 50 ms)
      and doubles typing speed (TPOT 28 -> 13.5 ms).
    * Cost: p99 TTFT rises 177 -> 305 ms (time in the queue), still under
      the 500 ms SLO. Median TTFT actually IMPROVED (100 -> 65 ms).
    * Throughput did NOT drop (3,667 -> 3,695 tok/s): the GPU was already
      doing all it could; the cap only changes who waits, and where.
    * Peak 101 in the system = 64 in the batch + up to ~37 in the queue.

    CAVEAT: 30/s is at the edge (done/s 28.9). A longer run (60+ s) should
    confirm the queue does not keep growing.
    NEXT: try other caps (32, 48, 96) to find the best value.
=============================================================================
"""
from runner import require_server, run

require_server("default", "seqs64")

RUNS = {
    "rate25": ["--request-rate", "25", "--num-prompts", "500"],
    "rate30": ["--request-rate", "30", "--num-prompts", "600"],
}

for run_name, args in RUNS.items():
    run("e3", run_name, args)
