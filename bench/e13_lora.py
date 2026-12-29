"""
=============================================================================
EXPERIMENT E13: Multi-LoRA, many customized models on one GPU
=============================================================================
Phase       5 (tuning), serving many models or adapters
Status      DONE (2026-12-29)

QUESTION
    1. Do the adapters really change behavior, while sharing ONE base model?
    2. Can requests for DIFFERENT adapters run in the same batch?
    3. What does LoRA cost in speed: enabling it, using one adapter, mixing three?

WHY
    A LoRA adapter adds a small pair of matrices (A, B; rank 16) to each layer:
        output = W·x + B·(A·x)
    W (the big base model) is loaded ONCE and shared by every request; each
    request only adds its own adapter's small extra math. So one GPU can serve
    many fine-tuned variants instead of one GPU per variant.

PREPARATION (once)
    1. ./deploy/serve.sh tuned          then  python bench/data/make_e13_data.py
       (the base model writes styled answers: pirate, formal butler, 5-year-old)
    2. stop the server (Ctrl+C), then  uv pip install peft  and  python train/train_lora.py
       (trains 3 adapters into adapters/pirate, adapters/formal, adapters/kid)

SERVER (run this file once per profile)
    tuned   0.5B, LoRA NOT enabled (control)          ->  ./deploy/serve.sh tuned
    lora    0.5B + 3 adapters, up to 4 per batch       ->  ./deploy/serve.sh lora

WHAT IT DOES
    on `lora` only:
      behavior   4 new questions (not in the training data) to: base, pirate, formal, kid
                 -> bench/e13_behavior.md
      one batch  4 requests sent AT THE SAME TIME, each to a different adapter
    on both profiles (random prompts 256 in / 128 out):
      base_c1, base_rate20         requests use the base model only
    on `lora` also:
      one_c1, one_rate20           every request uses the "pirate" adapter
      mixed_rate20                 each request picks pirate / formal / kid at random

WHAT TO COMPARE
    TPOT p50 and throughput:  tuned base  vs  lora base  vs  one adapter  vs  mixed adapters

RESULT (2026-12-29)
    adapters: 8.8M trainable parameters each (1.75% of the model), 35 MB each,
              trained in 12-19 s; server start 43 s with LoRA vs 19 s without

    time per token (TPOT p50)        1 user     20 req/s
    base, server WITHOUT LoRA         4.07 ms    7.23 ms   (control)
    base, server WITH LoRA            4.07 ms    8.12 ms   (+12% under load, even without an adapter)
    one adapter (pirate)              5.27 ms   10.59 ms   (+30% vs base on the same server)
    mixed (pirate/formal/kid)            -      12.31 ms   (+16% vs one adapter)
    throughput at 20 req/s stayed ~2,400-2,450 tok/s in all cases (the server kept up)

    one batch: 4 requests to 4 different "models" (base, pirate, formal, kid) sent
    together finished in 359 ms, about one request's time -> they shared the batch.

    behavior (bench/e13_behavior.md):
      kid    clearly works ("like giant houses", "making their own juice from the sun")
      pirate / formal  barely changed. The 0.5B that WROTE the training data followed
             those style instructions only weakly, and an adapter can only learn what
             is in its data. Better data (written by a bigger model) is the fix.

    * Multi-LoRA works: one 1 GB base + three 35 MB adapters instead of three 1 GB models.
    * Cost: ~30% per token for adapter requests on this small model, ~16% more when
      different adapters share a batch, and ~12% for having LoRA enabled at all under load.
=============================================================================
"""
import time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from runner import BENCH, require_server, run, server_model

profile = require_server("tuned", "lora")
BASE = server_model()

if profile == "lora":
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
    models = [BASE, "pirate", "formal", "kid"]
    print("served models:", [m.id for m in client.models.list().data])

    def ask(model, q, max_tokens=90):
        r = client.chat.completions.create(model=model, temperature=0, max_tokens=max_tokens,
                                           messages=[{"role": "user", "content": q}])
        return r.choices[0].message.content.strip()

    # ---------- 1) behavior: same question, four "models" from one base ----------
    questions = ["What are the pyramids of Egypt?", "How is chocolate made?",
                 "Why do cats purr?", "What is photosynthesis?"]
    lines = ["# E13 behavior: one base model + three LoRA adapters\n"]
    for q in questions:
        lines.append(f"## {q}\n")
        print(f"\n### {q}")
        for m in models:
            a = ask(m, q)
            label = "base" if m == BASE else m
            print(f"  [{label}] {a[:150]}")
            lines.append(f"**{label}:** {a}\n")
    (BENCH / "e13_behavior.md").write_text("\n".join(lines))
    print(f"\nsaved bench/e13_behavior.md")

    # ---------- 2) one batch, four different adapters at the same time ----------
    q = "Describe the sun in one sentence."
    t = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda m: ask(m, q, 60), models))
    print(f"\n4 requests, 4 different adapters, sent together, all done in {(time.perf_counter() - t) * 1000:.0f} ms:")
    for m, a in zip(models, answers):
        print(f"  [{'base' if m == BASE else m}] {a[:120]}")

# ---------- 3) speed ----------
run("e13", "base_c1",     ["--max-concurrency", "1", "--num-prompts", "20"])
run("e13", "base_rate20", ["--request-rate", "20", "--num-prompts", "300"])
if profile == "lora":
    run("e13", "one_c1",       ["--max-concurrency", "1", "--num-prompts", "20", "--lora-modules", "pirate"])
    run("e13", "one_rate20",   ["--request-rate", "20", "--num-prompts", "300", "--lora-modules", "pirate"])
    run("e13", "mixed_rate20", ["--request-rate", "20", "--num-prompts", "300",
                                "--lora-modules", "pirate", "formal", "kid"])
