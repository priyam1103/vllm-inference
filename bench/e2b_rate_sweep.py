"""
=============================================================================
EXPERIMENT E2b: Rate sweep, the real capacity for realistic traffic
=============================================================================
Phase       5 (tuning), baseline
Status      DONE (2026-12-29): capacity ~25 requests/s

QUESTION
    How many requests per second of realistic traffic (users arriving at
    random moments) can the server handle while keeping its promise (SLO)?

WHY
    E2 showed that at 40 requests/s the server falls behind: it finished only
    ~29.5/s, so a queue built up (p99 TTFT ~3 s). The wave test's ~44/s
    overstated capacity because it never sends more than the server finishes.
    Every tuning experiment needs the real number as its starting point.

HOW TO READ THE RESULT
    For each rate, check:
      1. done/s ~= sent/s ?        if done/s is lower, the server can't keep up
      2. p99 TTFT < 500 ms ?       the SLO for waiting before the first word
      3. p99 ITL  < 50 ms ?        the SLO for stutters
    CAPACITY = the highest rate that passes all three.

SERVER
    profile `default`          ->  ./deploy/serve.sh default

RUNS
    random arrivals, fixed lengths (256 in / 128 out), about 20 seconds each:
    rate10   10 requests/s   200 requests
    rate20   20 requests/s   400 requests
    rate25   25 requests/s   500 requests
    rate30   30 requests/s   600 requests

HOW TO RUN
    Terminal 1:  ./deploy/serve.sh default
    Terminal 2:  python bench/e2b_rate_sweep.py
    Notebook:    the comparison cell with EXPERIMENT = "e2b"

RESULT (2026-12-29)
    sent/s  done/s  peak in  tok/s   TTFT p50/p99   TPOT p50   ITL p50/p99   gaps>50ms   SLO
      10      9.7      31    1,243     28 /  49 ms    5.5 ms     4.8 / 19 ms    0.0%      PASS
      20     19.4      57    2,483     35 /  70 ms    7.5 ms     5.4 / 29 ms    0.0%      PASS
      25     24.2      69    3,096     41 /  78 ms    9.5 ms     5.8 / 32 ms    0.1%      PASS
      30     28.2     187    3,605     96 / 204 ms   28.3 ms    13.9 / 76 ms   18.9%      FAIL (stutters, falling behind)
    (done/s is slightly below sent/s even when healthy: the run time includes
     the last ~0.6 s while the final answers finish.)

    CAPACITY: ~25 requests/s of realistic traffic (~3,100 tok/s), somewhere
    between 25 and 30. The limit is a cliff, not a slope: from 25 to 30/s,
    requests in the system jump 69 -> 187, typing slows 3x, stutters appear.
    Up to 25/s the experience is excellent: p99 TTFT < 80 ms, p99 ITL < 35 ms.

    BIG LESSON: stutters are NOT built into the server. They appear only when
    it is pushed past capacity (E2 at 40/s) or hit with synchronized bursts
    (the wave test). Below capacity they vanish.

    NEXT: tuning experiments are measured at 30/s (just past the cliff):
    a useful setting should move 30/s from FAIL to PASS.
=============================================================================
"""
from runner import require_server, run

require_server("default")

RUNS = {
    "rate10": ["--request-rate", "10", "--num-prompts", "200"],
    "rate20": ["--request-rate", "20", "--num-prompts", "400"],
    "rate25": ["--request-rate", "25", "--num-prompts", "500"],
    "rate30": ["--request-rate", "30", "--num-prompts", "600"],
}

for run_name, args in RUNS.items():
    run("e2b", run_name, args)
