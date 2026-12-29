"""
=============================================================================
EXPERIMENT E2: Realistic traffic vs the wave test
=============================================================================
Phase       5 (tuning), investigation
Status      READY TO RUN

QUESTION
    Are the long first-token waits (p99 TTFT ~1.4 s) and the stutters
    (p99 ITL ~95 ms) real problems, or side effects of how the wave test
    sends traffic?

WHY
    The wave test keeps exactly 128 users busy, all with identical lengths.
    So users start together, finish together, and their prompts are processed
    in big bursts. Those bursts slow down everyone who is already typing:
    stutters cluster at the start and end of every answer (positions 0-7
    and 125-126 in the stutter analysis).
    Real users arrive at random moments and want different answer lengths,
    so prompt processing should be spread out more evenly.

HYPOTHESIS
    With random arrivals, the TTFT tail and the stutters shrink a lot, and
    the start/end clustering mostly disappears.

SERVER
    profile `default`          ->  ./deploy/serve.sh default

RUNS (change one thing at a time)
    wave128        128 users at a time, identical lengths   (the worst case, for reference)
    poisson40      users arrive at RANDOM moments, ~40 per second, identical lengths
    poisson40_var  random arrivals AND varied lengths (prompts 128-384, answers 64-192 tokens)

    ~40 per second keeps the server about as busy as the wave test (which
    finished ~44 requests per second), so we compare the SHAPE of traffic,
    not a lighter load.

WHAT TO COMPARE
    TTFT p50/p99, ITL p99, output throughput, and in the notebook:
    stutter_profile(<run>): share of gaps > 50 ms and where in the answer they occur

HOW TO RUN
    Terminal 1:  ./deploy/serve.sh default
    Terminal 2:  python bench/e2_realistic_traffic.py
    Notebook:    compare_plot(*find("e2__*"))
                 for r in find("e2__*"): stutter_profile(r)

RESULT (2026-12-29, 512 requests per run)
    run             req/s done   tok/s   TTFT p50 / p99    TPOT p50   ITL p50 / p99   gaps > 50 ms
    wave128           43.9       5,620   286 / 1,459 ms    20.6 ms    11 /  95 ms     10% (start/end of answers)
    poisson40         29.5       3,777   198 / 3,092 ms    53.1 ms    26 / 125 ms     43% (all through answers)
    poisson40_var     29.4       3,767   199 / 2,731 ms    56.2 ms    49 / 114 ms     50% (all through answers)

    Hypothesis REJECTED: random arrivals made things much WORSE, not better.
    * We sent 40 requests/s, but the server only finished ~29.5/s. It could
      not keep up, so the queue kept growing: up to ~350 requests in the
      system (above the 256 cap), p99 TTFT ~3 s, typing ~2.6x slower.
    * So 40/s is NOT ~90% of capacity for this traffic. The wave test's
      44 req/s overstated what the server can sustain with random arrivals.
    * Stutters are no longer bunched at the start/end of answers; they are
      everywhere (long gaps at almost every other token position).
    * Likely reason (to verify): with random arrivals almost every step mixes
      new prompts with typing users, while the wave test had long stretches
      of pure typing (its peak was ~11,000 tok/s in those stretches).
    NEXT: find the sustainable rate for random arrivals (sweep 10/20/25/30 per second).
=============================================================================
"""
from runner import require_server, run

require_server("default")

RUNS = {
    "wave128":       ["--max-concurrency", "128", "--num-prompts", "512"],
    "poisson40":     ["--request-rate", "40", "--num-prompts", "512"],
    "poisson40_var": ["--request-rate", "40", "--num-prompts", "512", "--random-range-ratio", "0.5"],
}

for run_name, args in RUNS.items():
    run("e2", run_name, args)
