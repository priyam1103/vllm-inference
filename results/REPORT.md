# Serving an open-source LLM on one RTX 3060: final report

**Period:** 2026-12-27 to 2026-12-29 · **Engine:** vLLM 0.36.0 · **GPU:** NVIDIA RTX 3060, 12 GB (Ampere, SM86)
**Models:** Qwen2.5-0.5B-Instruct (16-bit), Qwen2.5-3B-Instruct-AWQ and Qwen2.5-7B-Instruct-AWQ (4-bit)

## Summary

> **On one RTX 3060, Qwen2.5-0.5B-Instruct serves about 30 chat requests per second
> (~3,700 output tokens/s) of realistic traffic while keeping p99 time-to-first-token under
> 500 ms and p99 inter-token gaps under 50 ms**, using vLLM with `--max-num-seqs 64`.
> It runs as a Docker Compose stack: a private vLLM container, an API gateway (keys, rate
> limits, usage per user), and Prometheus + Grafana monitoring.

The most useful findings:

| Finding | Impact |
|---|---|
| A batch cap of 64 instead of 256 | capacity within the SLO **25 → 30 req/s** (+20%), with no throughput loss |
| Realistic (random) arrivals vs a fixed-concurrency test | the fixed test **overstated** capacity (44 vs ~25-30 req/s) |
| Model size is the biggest cost lever | 0.5B → 3B: quality 5.5 → 7.5 / 8, throughput ÷3; 7B: ÷7 |
| Structured output (JSON schema / choice) | usable outputs **0/30 → 30/30**, and 9% faster |
| 8-bit integer KV cache (7B, long prompts) | **1.94×** KV memory, median first-token wait **4.5× shorter** |
| n-gram speculative decoding | **2.5×** faster for one user on rewrite tasks, up to **3× slower** under load |
| CUDA graphs | **44%** faster per token on the 0.5B, 8% on the 7B |

---

## 1. Setup

| | |
|---|---|
| GPU | RTX 3060 12 GB · measured ~321-360 GB/s memory bandwidth · driver 595, CUDA 13.2 |
| CPU / RAM | Ryzen 7 9700X · 30 GB |
| Software | vLLM 0.36.0 (pip env `.vllm`, and the official image `vllm/vllm-openai:v0.36.0`) |
| Base settings | `--gpu-memory-utilization 0.8 --max-model-len 4096` |
| Default workload | random prompts, 256 tokens in, 128 out (`--ignore-eos`) |
| SLO | p99 TTFT < 500 ms · p99 ITL < 50 ms · finished requests keep up with arrivals |

**KV memory per token** (from each model's config): 0.5B **12 KB** · 3B **36 KB** · 7B **56 KB**.
With 80% of the GPU: 0.5B fits ~680,000 tokens of conversation, the 7B only ~59,000.

## 2. Method

* Every experiment lives in `bench/e<N>_*.py` with its question, hypothesis, settings and results.
* Server settings are named profiles in `deploy/serve.sh` (one change per profile).
* `bench/runner.py` gives each run **fresh random prompts** (a new seed), saves per-token
  detail, records the server profile and model inside each result, and samples the server's
  own running/waiting counters during the run.
* Capacity = the highest **realistic** arrival rate (random, Poisson) that still passes the SLO.

## 3. Results

### E0: load curve, fixed concurrency (0.5B, default settings)
| users at once | tok/s | TTFT p50 / p99 | TPOT p50 |
|---|---|---|---|
| 1 | 240 | 15 / 25 ms | 4.1 ms |
| 8 | 1,472 | 66 / 84 ms | 5.0 ms |
| 32 | 3,760 | 100 / 265 ms | 7.0 ms |
| 128 | ~5,650 (cold) | 283 / ~1,400 ms | ~20 ms |

One user is bounded by reading the weights (~70% of the memory-bandwidth limit). Throughput
rises 6× from 1 to 8 users almost for free, then flattens as the GPU's compute fills up.

### E1: per-step token budget: **inconclusive, mislabeled**
Both profiles turned out to use 2,048 tokens per step (`vllm serve` defaults to 2,048 on GPUs
under 70 GB; the 8,192 seen earlier came from the offline `LLM()` class). The experiment
compared the setting with itself. Its real outcome was two methodology lessons (section 6).

### E2 / E2b: realistic traffic and the real capacity (0.5B, default)
| sent / s | done / s | TTFT p50 / p99 | ITL p99 | gaps > 50 ms | SLO |
|---|---|---|---|---|---|
| 10 | 9.7 | 28 / 49 ms | 19 ms | 0.0% | pass |
| 20 | 19.4 | 35 / 70 ms | 29 ms | 0.0% | pass |
| 25 | 24.2 | 41 / 78 ms | 32 ms | 0.1% | pass |
| 30 | 28.2 | 96 / 204 ms | 76 ms | 18.9% | **fail** |
| 40 | 29.5 | 198 / 3,092 ms | 125 ms | 43% | **fail** (overloaded) |

Capacity is a **cliff**, not a slope. Stutters only appear past capacity or with synchronized
bursts; below capacity they vanish.

### E3: batch cap (`--max-num-seqs`)
| at 30 req/s | cap 256 (default) | **cap 64** |
|---|---|---|
| TPOT p50 | 28.3 ms | **13.5 ms** |
| ITL p99 | 78 ms | **44 ms** |
| gaps > 50 ms | 20% | **0.1%** |
| TTFT p50 / p99 | 100 / 177 ms | 65 / 305 ms |
| throughput | 3,667 tok/s | 3,695 tok/s |
| SLO | fail | **pass** |

Confirmed twice (E3 and E8). Cap 32 was too small: the server could only finish ~25 req/s
(= 32 users ÷ ~1.28 s per request) and the queue exploded.

### E8: model size and 4-bit quantization (all with cap 64)
| | 0.5B 16-bit | 3B AWQ 4-bit | 7B AWQ 4-bit |
|---|---|---|---|
| quality (8 questions) | ~5.5 / 8, invents facts | **~7.5 / 8** | ~7 / 8 |
| one user, TPOT | 4.1 ms | 7.8 ms | 14.5 ms |
| max throughput | ~3,600 tok/s | ~1,100 tok/s | ~540 tok/s |
| passes strict SLO | up to 30 req/s | no (stutters even at 5/s) | no (even at 2/s) |

4-bit weights let a 7B fit on 12 GB and help single users (less data to read), but under load
the GPU is limited by math, so capacity drops roughly with model size.

### E9: speculative decoding (TPOT, lower is better)
| | 7B | 7B + n-gram | 3B | 3B + 0.5B draft |
|---|---|---|---|---|
| rewrite, 1 user | 14.4 ms | **5.8 ms** | 7.8 ms | **5.3 ms** |
| chat, 1 user | 14.4 ms | 14.3 ms | 7.8 ms | 9.4 ms |
| chat, 16 users | 17.1 ms | 53.6 ms | 9.6 ms | 19.3 ms |

Free guesses (n-gram) win on copy-heavy text for few users. A draft model needs to be far
cheaper than the target; the 0.5B is only ~2× cheaper than the 3B. A 0.5B cannot draft for
the 7B at all (vocabulary 151,936 vs 152,064). Every variant hurts under load.

### E10: structured output (0.5B)
| | usable as is | correct |
|---|---|---|
| extraction, just asking | **0 / 30** (always wrapped in code fences) | 25 / 30 |
| extraction, JSON schema enforced | **30 / 30** | 26 / 30 |
| classification, just asking | 2 / 24 ("Positive") | 24 / 24 |
| classification, choice enforced | **24 / 24** | 24 / 24 |

No measurable cost per token; answers 9% shorter, so 9% more requests/s. Format is
guaranteed, truth is not ("15 January 2026" → "1501-01-20" in a perfectly valid format).

### E11: tool calling (18 questions, 3 tools; scores adjusted for checker strictness)
| | 0.5B | 3B | 7B |
|---|---|---|---|
| really correct | 12 / 18 | **17 / 18** | **17 / 18** |
| typical failure | missed info, wrong/half calls, retry loop | invented a tool | dropped part of an answer |

### E12: CUDA graphs on vs off (TPOT)
| | 1 user | under load |
|---|---|---|
| 0.5B | 4.1 → 5.9 ms (**+44%** without graphs) | +26-29% |
| 7B | 14.5 → 15.6 ms (+8%) | 0-20% |

Cost of graphs with cap 64: 0.15 GiB and ~1-2 s at startup. Keep them on.

### E13: multi-LoRA (0.5B + three 35 MB adapters, 1.75% of parameters each)
| TPOT | 1 user | 20 req/s |
|---|---|---|
| base, LoRA disabled | 4.07 ms | 7.23 ms |
| base, LoRA enabled | 4.07 ms | 8.12 ms |
| one adapter | 5.27 ms | 10.59 ms |
| mixed adapters | - | 12.31 ms |

Four "models" from one copy of the weights, served in the same batch. The "kid" style worked;
pirate and formal barely changed, because the 0.5B wrote weak training data for them.

### E14: KV cache precision (7B)
| | 16-bit (FlashAttention) | 16-bit (Triton) | **8-bit int (Triton)** |
|---|---|---|---|
| KV tokens | 59,392 | 50,176 | **97,280** |
| 1 user, TPOT | 14.46 ms | 14.27 ms | 14.28 ms |
| 32 × 3,000-token prompts: running at once | 19 | 16 | **31** |
| median wait for first word | 34.7 s | 38.3 s | **8.5 s** |
| total throughput | 93 tok/s | 95 tok/s | 96 tok/s |

fp8 KV is not possible on this GPU (FlashInfer needs the CUDA compiler; Triton fp8 needs SM89+).
`int8_per_token_head` works and saves the same memory. Extra memory changes **who waits**,
not how much work gets done.

## 4. Chosen configuration

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --gpu-memory-utilization 0.8 --max-model-len 4096 \
  --max-num-seqs 64 \                                   # E3: +20% capacity within the SLO
  --enable-auto-tool-choice --tool-call-parser hermes   # E11
# defaults kept: CUDA graphs on (E12), prefix caching on, chunked prefill on
```
Per request: enforce formats with `response_format` / `structured_outputs` (E10).

**When to choose differently**

| If the product needs… | Use |
|---|---|
| many users, simple tasks | the configuration above (0.5B, ~30 req/s) |
| reliable facts, tool use | Qwen2.5-3B-AWQ (quality ~ the 7B, 2× faster; plan ~6× fewer users per GPU) |
| long documents or long chats | add `--kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN` (E14) |
| low traffic, copy-heavy outputs (editing, RAG) | n-gram speculative decoding (E9) |
| many customer-specific variants | multi-LoRA (E13) |

## 5. Deployment

```
users ──▶ gateway :9000 ──(private network)──▶ vLLM container (GPU, no public port)
           ├ API keys        ┐
           ├ 30 req/min/key  │──▶ /metrics ──▶ Prometheus :9095 ──▶ Grafana :3000
           ├ max_tokens ≤ 512│
           └ tokens per user ┘
```
* `deploy/docker-compose.yml`: one command (`docker compose -f deploy/docker-compose.yml up -d`);
  health checks; the gateway starts only once vLLM is healthy; automatic restarts.
* `gateway/app.py`: verified 401 without a key, 429 past 30 requests/minute, exact per-user
  token counts (906 prompt / 153 completion over 30 requests, matching by hand).
* Grafana dashboard: running vs waiting, KV usage, tokens/s, TTFT and ITL p50/p99, prefix-cache
  hit rate, per-user requests and tokens.

## 6. Lessons

1. **Test with realistic traffic.** Fixed-concurrency tests self-limit and overstate capacity.
2. **Start every run from the same state.** Reused prompts hit the prefix cache and made one
   run look 57% faster.
3. **Confirm the setting actually in effect.** E1 compared 2,048 with 2,048.
4. **Check that the measurement measures what you think.** A checker counted "700665200" as
   containing the right answer "7006652".
5. **Check hardware support before planning around a feature.** fp8 KV needs a newer GPU.
6. **Model choice beats flag tuning** for cost: quality and capacity both move ×3-7.
7. **Every optimization has a regime.** Speculation helps idle GPUs and hurts busy ones;
   int8 KV helps when memory is full and does nothing when it isn't.
8. **Format is guaranteed, truth is not.** Structured output and tool calling still need validation.

## 7. Open items

* Rerun the step-budget experiment properly (512 vs 2,048 vs 8,192), especially for the 3B/7B,
  whose stutters come from heavy prompt processing.
* Confirm the 30 req/s result with a longer (60 s+) run, and try caps 48 and 96.
* A load test through the gateway with a raised limit, to watch the dashboard under pressure.
* Better LoRA training data (written by a bigger model).
* Phase 7 (optional): the same stack on a cloud GPU, and cost per million tokens.
* Track 2: a hand-written mini engine benchmarked against vLLM with these scripts.

## Appendix: where everything is

| Path | Contents |
|---|---|
| `bench/e*.py` | each experiment, with its question, settings and recorded result |
| `bench/runner.py`, `deploy/serve.sh` | the benchmark runner and the server profiles |
| `bench/*.json`, `*.queue.csv`, `bench/logs/` | raw results, server-side queue samples, server logs |
| `results/phase4_load_test.png` | the load-curve chart |
| `deploy/docker-compose.yml`, `deploy/monitoring/` | the packaged stack and dashboards |
| `gateway/` | the API gateway (keys in `gateway/.env`, not committed) |
| `train/train_lora.py`, `adapters/` | LoRA training and the three adapters |
| `VLLM_LEARNING_MAP.md` | what was covered, and what's left |
