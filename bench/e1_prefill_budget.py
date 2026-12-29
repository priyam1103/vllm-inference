"""
=============================================================================
EXPERIMENT E1: Per-step token budget (--max-num-batched-tokens)
=============================================================================
Phase       5 (tuning), scheduling family
Status      DONE (2026-12-29); hypothesis REJECTED

QUESTION
    At 128 users, do smaller steps remove the stutters (p99 ITL ~95 ms)?

WHY
    Each step processes at most N tokens (default 8192): one token for every
    user who is typing, plus chunks of new users' prompts. A step full of
    prompt tokens is slow, and everyone typing has to wait for it. A smaller
    budget (2048) cuts prompts into more, smaller steps.

HYPOTHESIS
    p99 ITL drops below 50 ms; TTFT may rise a little (prompts need more steps).

SERVER (run this file once per profile)
    1st:  profile `default`    (budget 8192)  ->  ./deploy/serve.sh default
    2nd:  profile `mnbt2048`   (budget 2048)  ->  ./deploy/serve.sh mnbt2048

WORKLOAD
    128 users at a time, 512 requests, 256 in / 128 out (the "wave test")
    run TWICE per profile, to measure run-to-run variation

WHAT TO COMPARE
    ITL p99 (stutters), TTFT p50/p99, output throughput.
    A difference only counts if it is bigger than the gap between the two
    repeats of the same profile.

HOW TO RUN
    Terminal 1:  ./deploy/serve.sh default      Terminal 2:  python bench/e1_prefill_budget.py
    Terminal 1:  ./deploy/serve.sh mnbt2048     Terminal 2:  python bench/e1_prefill_budget.py
    Notebook:    compare_plot(*find("e1__*"))

RESULT
    profile    tok/s    TTFT p50 / p99    ITL p99
    default    5,652    283 / 1,400 ms    95 ms
    default    5,651    282 / 1,448 ms    95 ms
    mnbt2048   5,621    284 / 1,410 ms    95 ms
    mnbt2048   5,646    282 / 1,406 ms    95 ms
    No difference beyond run-to-run variation (~0.5%).

    CORRECTION (found 2026-12-29 in phase 6): the comparison was 2048 vs 2048.
    The 8192 default came from the offline LLM() run. For `vllm serve` on a GPU
    like the RTX 3060 (< 70 GB), vLLM's default budget is 2048 tokens per step
    (vllm/engine/arg_utils.py: OPENAI_API_SERVER -> 2048), so the "default" and
    "mnbt2048" profiles were IDENTICAL. That is why the results matched to 0.5%.
    E1 did not test the budget at all. Lesson: confirm the setting in effect
    (from the server log or the code), not the one you assume.

LESSONS FROM THIS EXPERIMENT
    * The benchmark's prompts come from a seed. Reusing a seed made a run look
      57% faster because its prompts were still in the prefix cache.
      -> runner.py now uses a fresh seed every run.
    * Looking at individual gaps (stutter_profile in the notebook) showed the
      stutters bunch at the START and END of answers: other users' prompts
      being processed in the same steps. -> investigated in E2.
=============================================================================
"""
from runner import require_server, run

require_server("default", "mnbt2048")

RUNS = {
    "wave128_a": ["--max-concurrency", "128", "--num-prompts", "512"],
    "wave128_b": ["--max-concurrency", "128", "--num-prompts", "512"],   # repeat: measures variation
}

for run_name, args in RUNS.items():
    run("e1", run_name, args)
