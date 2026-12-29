"""
=============================================================================
EXPERIMENT E12: CUDA graphs on vs off
=============================================================================
Phase       5 (tuning), execution speed
Status      DONE (2026-12-29)

QUESTION
    How much faster is each step because vLLM records the GPU work once
    (CUDA graphs) and replays it, instead of the CPU launching hundreds of
    small GPU jobs every step? And what does the recording cost at startup?

WHY
    One step = hundreds of kernel launches (~250+ for the 0.5B), each costing
    the CPU a few microseconds. For a small model the GPU work per step is
    only ~4 ms, so that launch time is a big share. For the 7B each GPU job is
    much bigger, so the launch time should matter less.
    --enforce-eager turns graphs (and the related compile step) off.

HYPOTHESIS
    0.5B: eager is clearly slower per token, maybe 1.5-2x for one user.
    7B:   only a small difference (the GPU work dominates).
    Startup is faster without graphs, and the KV cache gets the memory the
    graphs would have used.

SERVER (run this file once per profile)
    tuned          0.5B, cap 64, graphs ON (default)   ->  ./deploy/serve.sh tuned
    tuned_eager    0.5B, cap 64, graphs OFF             ->  ./deploy/serve.sh tuned_eager
    q7b_awq        7B,   cap 64, graphs ON              ->  ./deploy/serve.sh q7b_awq
    q7b_eager      7B,   cap 64, graphs OFF             ->  ./deploy/serve.sh q7b_eager

RUNS (random prompts, 256 in / 128 out)
    single   1 user at a time, 20 requests
    rate<N>  random arrivals: 0.5B at 20 and 30 per second, 7B at 2 and 4 per second

STARTUP FACTS (read from bench/logs/server_<profile>.log, which serve.sh now writes)
    startup time ("init engine ... took"), graph recording time and memory,
    weight memory, KV cache size in tokens

WHAT TO COMPARE
    TPOT p50 (time per token), TTFT, throughput at the same rate, SLO pass/fail,
    and the startup facts

HOW TO RUN (about 1-2 minutes per profile)
    Terminal 1:  ./deploy/serve.sh <profile>      Terminal 2:  python bench/e12_cuda_graphs.py
    for tuned, tuned_eager, q7b_awq, q7b_eager. Then say "check".

RESULT (2026-12-29), time per token (TPOT p50)
    model  load        graphs ON   graphs OFF   graphs OFF is…
    0.5B   1 user       4.1 ms      5.9 ms       44% slower (240 -> 166 tok/s)
    0.5B   20 req/s     7.7 ms      9.7 ms       26% slower
    0.5B   30 req/s    12.8 ms     16.5 ms       29% slower (throughput -6%, p99 ITL 45 -> 49 ms)
    7B     1 user      14.5 ms     15.6 ms        8% slower
    7B     2 req/s     21.6 ms     21.4 ms       no difference
    7B     4 req/s     46.7 ms     56.1 ms       20% slower (throughput about the same)

    startup facts      tuned     tuned_eager   q7b_awq   q7b_eager
    engine init        5.5 s     14.8 s        11.0 s    4.9 s
    graph recording    1 s, 0.15 GiB   -       2 s, 0.15 GiB   -
    KV cache tokens    679,936   688,128       59,392    61,440

    * Graphs matter most for the SMALL model: each step is short, so the CPU's
      hundreds of separate launches are a big share of it. For the 7B each GPU
      job is bigger and the launches matter much less (8% for one user).
    * The 7B at 4 req/s shows a 20% gap again: steps there mix many users and
      prompts, and eager mode adds launch time to every one of those steps.
    * Cost of graphs: only 0.15 GiB with cap 64 (graphs are recorded only up to
      64 users) = 1-3% fewer KV tokens, and 1-2 s of recording at startup.
      (Engine-init times vary for other reasons, e.g. cached compilation.)
    * Verdict: keep graphs ON (the default). Use --enforce-eager only to debug.
=============================================================================
"""
import re
from runner import BENCH, require_server, run

profile = require_server("tuned", "tuned_eager", "q7b_awq", "q7b_eager")

# ---------- startup facts from the server log ----------
log = BENCH / "logs" / f"server_{profile}.log"
patterns = {
    "startup":         r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s",
    "compile":         r"torch\.compile and initial profiling/warmup run together took ([\d.]+) s",
    "graph capture":   r"Graph capturing finished in (\d+) secs?, took ([\d.]+) GiB",
    "weights":         r"Model loading took ([\d.]+) GiB",
    "KV cache tokens": r"GPU KV cache size: ([\d,]+) tokens",
}
facts = {}
if log.exists():
    text = log.read_text(errors="ignore")
    for name, p in patterns.items():
        m = re.findall(p, text)
        if m:
            facts[name] = m[-1] if isinstance(m[-1], str) else " s, ".join(m[-1]) + " GiB"
    print(f"startup facts for '{profile}':")
    for name in patterns:
        print(f"   {name:<16} {facts.get(name, '(not in log: graphs off, or not printed)')}")
    (BENCH / f"e12_startup__{profile}.txt").write_text(
        "\n".join(f"{k}: {facts.get(k, '-')}" for k in patterns) + "\n")
else:
    print(f"(no server log at {log}: start the server with ./deploy/serve.sh so startup facts get recorded)")

# ---------- benchmarks ----------
RATES = {"tuned": [20, 30], "tuned_eager": [20, 30], "q7b_awq": [2, 4], "q7b_eager": [2, 4]}
run("e12", "single", ["--max-concurrency", "1", "--num-prompts", "20"])
for rate in RATES[profile]:
    run("e12", f"rate{rate:02d}", ["--request-rate", str(rate), "--num-prompts", str(rate * 15)])
