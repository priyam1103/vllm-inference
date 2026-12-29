"""
=============================================================================
EXPERIMENT E8 (part 2): Speed and capacity of 4-bit bigger models
=============================================================================
Phase       5 (tuning), model choice / quantization
Status      DONE (2026-12-29)

QUESTION
    What does a better model cost? Compare the 0.5B model (16-bit) with a 3B
    and a 7B model stored in 4-bit (AWQ), all with the tuned batch cap of 64.

WHY
    4-bit weights take ~4x less memory than 16-bit, so bigger models fit on a
    12 GB GPU, and each step reads less data. But a bigger model still does
    more math per token, and its KV cache per token is larger, so fewer users
    fit and each step is slower. This experiment measures the real price.

HYPOTHESIS
    * Memory (startup log): 0.5B ~0.9 GiB, 3B ~2.5 GiB, 7B ~5.5 GiB of weights;
      the KV cache shrinks accordingly (fewer tokens fit).
    * One user: typing slows from ~4 ms/token (0.5B) to roughly 8-10 ms (3B)
      and 15-20 ms (7B).
    * Capacity (highest rate that passes the SLO) drops: roughly ~30/s (0.5B),
      ~10-15/s (3B), ~5/s (7B).

SERVER (run once per model)
    tuned     (0.5B, 16-bit)    ->  ./deploy/serve.sh tuned
    q3b_awq   (3B, 4-bit AWQ)   ->  ./deploy/serve.sh q3b_awq
    q7b_awq   (7B, 4-bit AWQ)   ->  ./deploy/serve.sh q7b_awq

RUNS (random prompts, 256 in / 128 out)
    single     one user at a time, 20 requests           -> best-case speed
    rate<N>    random arrivals at N requests/s, ~15 s     -> where is the cliff?
               rates depend on the model (a bigger model is slower):
               0.5B: 10, 20, 30     3B: 5, 10, 15, 20     7B: 2, 4, 6, 8

ALSO WRITE DOWN (from Terminal 1's startup log, for each model)
    "Model loading took ... GiB"         -> weight memory
    "GPU KV cache size: ... tokens"      -> how many tokens of conversation fit

HOW TO RUN
    Terminal 1:  ./deploy/serve.sh <profile>
    Terminal 2:  python bench/e8_quantization.py
    Notebook:    comparison cell with EXPERIMENT = "e8"

RESULT (2026-12-29, all with batch cap 64)
    ONE USER                 0.5B 16-bit   3B 4-bit   7B 4-bit
      TTFT                      15 ms        68 ms     144 ms
      typing (TPOT)            4.1 ms       7.8 ms    14.5 ms
      tokens/s per user          245          128        69

    MANY USERS               0.5B 16-bit   3B 4-bit   7B 4-bit
      max throughput        ~3,600 tok/s  ~1,100     ~540
      saturates at          ~30 req/s     ~9 req/s   ~4 req/s
      passes strict SLO     up to 30/s    none       none
      (failing check)                     ITL p99 82 ms at 5/s   ITL p99 156 ms at 2/s

    3B details   5/s: done 4.6, ITL p99 82 ms (stutters), TTFT p99 212 ms
                10/s: batch full (64), 18 waiting, TTFT p99 2.4 s
                20/s: 158 waiting, TTFT p99 17 s
    7B details   2/s: done 1.76, ITL p99 156 ms, TTFT p99 396 ms
                 6/s: batch full, 16 waiting, TTFT p99 3.8 s
                 8/s: 48 waiting, TTFT p99 9.1 s

    WHAT IT MEANS
    * Each step of a bigger model does more math per token. With many users
      the GPU is limited by math, not by reading weights, so 4-bit helps much
      less under load: capacity drops roughly with model size (6x, 14x params
      -> ~3x, ~7x less throughput).
    * The bigger models fail the strict SLO even at low load, on STUTTERS only:
      each new 256-token prompt is 6-14x heavier to process, so the steps that
      contain one are long, and everyone typing waits. A smaller step budget
      (--max-num-batched-tokens) may fix this -> worth testing (E1 revisited).
    * done/s under-reports for slow models in 15 s runs: the last requests take
      3-4 s to finish, which stretches the run.

    Quality: see e8_quality.py (0.5B ~5.5/8, 3B ~7.5/8, 7B ~7/8 with this test).
=============================================================================
"""
from runner import require_server, run

profile = require_server("tuned", "q3b_awq", "q7b_awq")

RATES = {"tuned": [10, 20, 30], "q3b_awq": [5, 10, 15, 20], "q7b_awq": [2, 4, 6, 8]}

run("e8", "single", ["--max-concurrency", "1", "--num-prompts", "20"])
for rate in RATES[profile]:
    run("e8", f"rate{rate:02d}", ["--request-rate", str(rate), "--num-prompts", str(rate * 15)])
