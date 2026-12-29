# Inference Engineering on one consumer GPU

Deploying, measuring, tuning and packaging an open-source LLM with **vLLM** on a single
**RTX 3060 (12 GB)**, end to end: from the first prompt to a monitored, API-key-protected,
Dockerized service. Every number below was measured on this machine.

> **Headline:** Qwen2.5-0.5B-Instruct serves **~30 requests/s (~3,700 output tokens/s)** of
> realistic chat traffic while keeping **p99 time-to-first-token < 500 ms** and
> **p99 inter-token latency < 50 ms**, after tuning one flag (`--max-num-seqs 64`, **+20% capacity**).

Full write-up with every table: **[results/REPORT.md](results/REPORT.md)**

---

## Contents
1. [What I built](#1-what-i-built)
2. [Key results](#2-key-results)
3. [Architecture](#3-architecture)
4. [Repository layout](#4-repository-layout)
5. [Components in detail](#5-components-in-detail)
6. [Experiments E0–E14](#6-experiments-e0e14)
7. [How to run it](#7-how-to-run-it)
8. [Metrics glossary](#8-metrics-glossary)
9. [Lessons learned](#9-lessons-learned)
10. [Roadmap](#10-roadmap)

---

## 1. What I built

| Phase | What | Outcome |
|---|---|---|
| 1. Run vLLM | offline generation, then an OpenAI-compatible server | `phase1_offline.py`, `deploy/serve.sh` |
| 2. Call the API | curl, Python client, streaming; TTFT and token gaps measured by hand | `phase2_measure.py` |
| 3. Chat app | multi-turn CLI chat with history; prefix-cache hits watched on `/metrics` | `app/chat.py` |
| 4. Load test | 1 → 128 concurrent users; latency vs throughput curve | `bench/e0_load_curve.py`, `results/phase4_load_test.png` |
| 5. Tuning | 15 controlled experiments, one change at a time (E0–E14) | `bench/e*.py` |
| 6. Packaging | Docker Compose: vLLM + API gateway + Prometheus + Grafana | `deploy/`, `gateway/` |
| 8. Write-up | report with setup, results, chosen config, lessons | `results/REPORT.md` |

## 2. Key results

| Lever | Result |
|---|---|
| **Batch cap** `--max-num-seqs 64` (default 256) | capacity within the SLO **25 → 30 req/s**, TPOT p50 28.3 → **13.5 ms**, same throughput |
| **Realistic traffic** (Poisson arrivals) vs fixed concurrency | the fixed test **overstated** capacity (44 vs ~25–30 req/s) |
| **Model size** 0.5B → 3B → 7B (4-bit) | quality 5.5 → **7.5** → 7 / 8, throughput 3,600 → 1,100 → 540 tok/s |
| **Structured output** (JSON schema / choice) | parseable answers **0/30 → 30/30**; **+9%** requests/s (shorter answers) |
| **Tool calling** | correct: 0.5B 12/18, 3B **17/18**, 7B **17/18** |
| **int8 KV cache** (7B, long prompts) | KV capacity **59k → 97k tokens**, median first-token wait **34.7 → 8.5 s** |
| **n-gram speculative decoding** (7B) | **2.5×** faster for one user on rewrites, **~3× slower** under load |
| **CUDA graphs** | turning them off: **+44%** per-token time on 0.5B, +8% on 7B |
| **Multi-LoRA** | 3 adapters (35 MB each) served from one base model in the same batch, **+30%** per-token cost |

### Hardware ceiling (single user, decode)
| Model | Weights | KV per token | TPOT (1 user) | Max throughput |
|---|---|---|---|---|
| Qwen2.5-0.5B (bf16) | ~1 GB | 12 KB | 4.1 ms | ~3,600 tok/s |
| Qwen2.5-3B (AWQ 4-bit) | ~2 GB | 36 KB | 7.8 ms | ~1,100 tok/s |
| Qwen2.5-7B (AWQ 4-bit) | ~5.5 GB | 56 KB | 14.5 ms | ~540 tok/s |

## 3. Architecture

```
                         ┌──────────────────────── docker compose (deploy/) ───────────────────────┐
                         │                                                                          │
 client ── :9000 ──────▶ │  gateway (FastAPI)  ──── private network ────▶  vLLM 0.36 (GPU)          │
 (OpenAI SDK / curl)     │   • Bearer API keys                              • continuous batching   │
                         │   • 30 req/min per key (429)                     • paged KV cache        │
                         │   • max_tokens cap (512)                         • prefix caching        │
                         │   • per-user token metrics                       • CUDA graphs           │
                         │          │                                       • NO public port        │
                         │          └──── /metrics ────┐          ┌──── /metrics                    │
                         │                         Prometheus :9095 (5 s scrape)                     │
                         │                                 │                                         │
                         │                          Grafana :3000 (8-panel dashboard)                │
                         └──────────────────────────────────────────────────────────────────────────┘
   Model weights: host ~/.cache/huggingface, mounted read-only into the vLLM container (not baked into the image)
```

Design choices:
- **vLLM has no published port**: the only way in is through the gateway.
- **The gateway waits** for vLLM's health check (`depends_on: service_healthy`); startup takes 30–60 s.
- **Monitoring is bound to 127.0.0.1** (local only).
- **Secrets** live in `gateway/.env`, which is never committed or baked into an image.

## 4. Repository layout

```
.
├── README.md                     ← this file
├── PROJECT_PLAN.md               ← the plan: Track 1 (deploy vLLM) and Track 2 (own mini engine)
├── VLLM_LEARNING_MAP.md          ← vLLM feature areas and their status
├── phase1_offline.py             ← first generation with the offline LLM() class
├── phase2_measure.py             ← streaming client that measures TTFT and token gaps
├── app/chat.py                   ← multi-turn chat CLI (history → prefix-cache hits)
├── bench/
│   ├── runner.py                 ← shared benchmark runner (fresh seeds, metadata, queue sampling)
│   ├── e0 … e14_*.py             ← one file per experiment: question, hypothesis, settings, RESULT
│   ├── plot.py                   ← charts
│   ├── data/make_e*_data.py      ← dataset generators for E9, E10, E13
│   └── *.json, *.queue.csv       ← raw results (per-request detail + server queue samples)
├── train/train_lora.py           ← LoRA fine-tuning (PEFT, r=16) for the multi-LoRA experiment
├── deploy/
│   ├── serve.sh                  ← named server profiles (one flag change per profile)
│   ├── docker-compose.yml        ← the packaged stack
│   └── monitoring/               ← Prometheus config, Grafana datasource + dashboard
├── gateway/
│   ├── app.py                    ← FastAPI gateway: auth, rate limit, caps, metrics
│   ├── Dockerfile, requirements.txt
│   └── .env                      ← API keys (NOT committed)
├── results/
│   ├── REPORT.md                 ← the full report
│   └── phase4_load_test.png
├── step1_one_token.ipynb         ← from-scratch notebook: tokens, prefill/decode, KV cache, batching, paging
└── phase5_tuning.ipynb           ← analysis notebook for the experiments
```

## 5. Components in detail

### 5.1 Server profiles: `deploy/serve.sh`
One script, many named configurations, so every experiment changes **exactly one thing**.
It records the active profile and model (read back by the runner) and keeps a log per profile.

| Profile | Change from base | Used in |
|---|---|---|
| `default` | vLLM defaults (2048-token step budget, 256 max users) | E0–E3 |
| `seqs32/48/64/96` | `--max-num-seqs N` | E3, E3b |
| **`tuned`** | `--max-num-seqs 64` (**the chosen config**) | E8–E13 |
| `tuned_eager` / `q7b_eager` | `--enforce-eager` (no CUDA graphs) | E12 |
| `q3b_awq` / `q7b_awq` | 3B / 7B AWQ 4-bit models | E8, E11 |
| `q7b_ngram` / `q3b_draft` | n-gram / 0.5B draft-model speculative decoding | E9 |
| `lora` | `--enable-lora` + 3 adapters (pirate, formal, kid) | E13 |
| `q7b_triton` / `q7b_kvint8` | Triton attention / int8 KV cache | E14 |

Base: `--gpu-memory-utilization 0.8 --max-model-len 4096 --enable-auto-tool-choice --tool-call-parser hermes`.

### 5.2 Benchmark runner: `bench/runner.py`
A wrapper around `vllm bench serve` that makes results trustworthy and traceable:
- **Fresh random seed every run**, so repeated prompts don't hit the prefix cache and fake a speedup (this happened once: a fake 57% gain).
- Result files are named `<experiment>__<run>__<profile>__s<seed>.json`, with per-request detail saved.
- **Metadata** (experiment, run, server profile, model) stored inside every result.
- **Server-side queue sampling**: polls vLLM's running/waiting gauges 4×/s into `*.queue.csv`.
- `require_server(...)` refuses to run against the wrong profile.

### 5.3 Experiments: `bench/e*.py`
Each file starts with a header (question, hypothesis, settings, how to run) and ends with
a **RESULT** section holding the measured numbers and the conclusion. See [section 6](#6-experiments-e0e14).

### 5.4 Chat app: `app/chat.py`
A streaming multi-turn CLI. It resends the whole history each turn, which is exactly
what makes **prefix caching** pay off: the shared prefix is served from cached KV pages
(visible as a rising `prefix_cache_hits` counter on `/metrics`).

### 5.5 API gateway: `gateway/app.py`
| Feature | Behaviour |
|---|---|
| Auth | `Authorization: Bearer <key>`; keys from `GATEWAY_KEYS="name:key,…"` → **401** otherwise |
| Rate limit | sliding window, `RATE_PER_MINUTE` per key (default 30) → **429** + `Retry-After` |
| Cost guard | caps `max_tokens` / `max_completion_tokens` at `MAX_TOKENS_CAP` (512) |
| Proxy | `/v1/chat/completions`, `/v1/completions` (streaming adds `include_usage`), `/v1/models` |
| Health | `/health` (no auth) checks upstream → 503 if vLLM is down |
| Metrics | `gateway_requests_total{user,status}`, `gateway_tokens_total{user,kind}`, `gateway_request_seconds` |

Verified: no key → 401; 30 × 200 then 429; per-user token counters matched hand-counted
usage exactly (906 prompt / 153 completion tokens over 30 requests).

### 5.6 Monitoring: `deploy/monitoring/`
Prometheus scrapes vLLM and the gateway every 5 s. The Grafana dashboard (auto-provisioned) has 8 panels:

| Panel | Source | Tells you |
|---|---|---|
| Running vs waiting requests | vLLM | is the batch full / are users queueing |
| KV cache usage % | vLLM | memory pressure → preemption risk |
| Generation tokens/s | vLLM | throughput |
| TTFT p50 / p99 | vLLM | responsiveness |
| Inter-token latency p50 / p99 | vLLM | streaming smoothness (stutters) |
| Prefix cache hit rate | vLLM | how much prompt work is reused |
| Requests by user / status | gateway | traffic, 401s, 429s |
| Tokens by user | gateway | usage / billing |

### 5.7 LoRA training: `train/train_lora.py`
PEFT LoRA (rank 16, alpha 32, all 7 projection matrices, 3 epochs) on Qwen2.5-0.5B:
1.75% trainable parameters and 35 MB per adapter. Three style adapters (pirate, formal, kid) are
trained from `bench/data/make_e13_data.py` output. Adapters aren't committed; re-run the script to rebuild them.

## 6. Experiments E0–E14

**Default workload:** random prompts, 256 tokens in, 128 out.
**SLO:** p99 TTFT < 500 ms · p99 ITL < 50 ms · completions keep up with arrivals.

| # | Question | Key numbers | Conclusion |
|---|---|---|---|
| **E0** | How do latency and throughput scale with concurrent users? | 1 user 240 tok/s, TPOT 4.1 ms → 32 users 3,760 tok/s, TPOT 7.0 ms | batching is nearly free until compute saturates |
| **E1** | Does the per-step token budget matter? | compared 2048 vs 2048 (mislabeled) | **inconclusive**; to be rerun as 512 / 2048 / 8192 |
| **E2/E2b** | Capacity under realistic (Poisson) traffic? | 25 req/s pass (ITL p99 32 ms), 30 req/s fail (76 ms, 19% stutters) | capacity is a **cliff**: ~25 req/s default |
| **E3/E3b** | Does a smaller batch cap help? | cap 64 at 30 req/s: ITL p99 **44 ms**, stutters 0.1%, pass; cap 32 tops out at ~25 req/s | **cap 64 → 30 req/s** (+20%) |
| **E8** | Bigger 4-bit models: quality vs speed? | quality 5.5 / 7.5 / 7 of 8; TPOT 4.1 / 7.8 / 14.5 ms | 3B AWQ is the quality sweet spot |
| **E9** | Speculative decoding? | 7B n-gram rewrite 14.4 → 5.8 ms; 16 users chat 17.1 → 53.6 ms | wins only on copy-heavy, low-load traffic |
| **E10** | Structured output? | free JSON 0/30 parseable → schema 30/30; labels 2/24 → 24/24 | guarantees format, not truth; no speed cost |
| **E11** | Tool calling by model size? | 12 / 17 / 17 of 18 correct | 3B ≈ 7B at 2× the speed |
| **E12** | CUDA graphs on vs off? | 0.5B 4.1 → 5.9 ms without; 7B 14.5 → 15.6 ms | keep on; costs 0.15 GiB |
| **E13** | Multi-LoRA cost? | base 4.07 ms, adapter 5.27 ms; at 20 req/s mixed 12.31 vs 7.23 ms | many "models" for one model's memory |
| **E14** | int8 KV cache (7B, 32 × 3,000-token prompts)? | KV 59k → 97k tokens; running 19 → 31; median TTFT 34.7 → 8.5 s | more memory changes **who waits**, not throughput (~95 tok/s) |

Detailed tables, per-percentile breakdowns and caveats: **[results/REPORT.md](results/REPORT.md)**.

### Chosen production config
```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --gpu-memory-utilization 0.8 --max-model-len 4096 \
  --max-num-seqs 64 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

| If you need… | Change |
|---|---|
| better answers and tool use | Qwen2.5-3B-AWQ (~6× fewer users per GPU) |
| long documents / long chats | `--kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN` |
| low-traffic editing / RAG rewrites | n-gram speculative decoding |
| per-customer variants | multi-LoRA |

## 7. How to run it

**Requirements:** NVIDIA GPU with ≥ 12 GB, recent driver, Docker + NVIDIA Container Toolkit
(for the stack), Python 3.12 (for the benchmarks), model downloaded to `~/.cache/huggingface`.

### Full stack (Docker)
```bash
# 1. create gateway/.env (never commit it)
cat > gateway/.env <<'EOF'
GATEWAY_KEYS=alice:<random-key>,bob:<random-key>
RATE_PER_MINUTE=30
MAX_TOKENS_CAP=512
EOF
chmod 600 gateway/.env

# 2. start
docker compose -f deploy/docker-compose.yml up -d
docker compose -f deploy/docker-compose.yml ps      # wait for vllm: healthy

# 3. call it
KEY=$(grep -oP 'alice:\K[^,]+' gateway/.env)
curl localhost:9000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Hi!"}]}'

# 4. dashboards: http://localhost:3000 (Grafana), http://localhost:9095 (Prometheus)
# 5. stop
docker compose -f deploy/docker-compose.yml down
```

Any OpenAI SDK works by pointing `base_url` at `http://localhost:9000/v1` with the key as `api_key`.

### Benchmarks (local vLLM)
```bash
python -m venv .vllm && .vllm/bin/pip install vllm==0.36.0 pandas
./deploy/serve.sh tuned                     # terminal 1
.vllm/bin/python bench/e2b_rate_sweep.py    # terminal 2 (any bench/e*.py)
```

## 8. Metrics glossary

| Metric | Meaning | Why it matters |
|---|---|---|
| **TTFT** | time to first token | how long the user stares at a blank screen |
| **TPOT** | time per output token (after the first) | reading speed of the stream |
| **ITL** | gap between consecutive tokens | p99 > 50 ms is a visible stutter |
| **p50 / p99** | median / 1-in-100 worst | the SLO is set on p99 |
| **Throughput** | output tokens/s across all users | cost efficiency |
| **Goodput** | requests/s that meet the SLO | the real capacity number |
| **KV usage** | % of the KV page pool in use | at ~100%: queueing, then preemption |
| **Running / waiting** | requests in the batch / in the queue | waiting > 0 under steady load means overload |

## 9. Lessons learned

1. **Test with realistic arrivals.** Fixed-concurrency tests throttle themselves and overstate capacity.
2. **Fresh data every run.** Reused prompts hit the prefix cache and faked a 57% speedup.
3. **Verify the setting actually in effect.** `vllm serve` defaults to a 2048-token step budget on GPUs under 70 GB (the offline `LLM()` class uses 8192), so E1 compared 2048 with 2048.
4. **Validate the checker.** A substring match counted "700665200" as containing "7006652".
5. **Check hardware support first.** fp8 KV needs SM89+; the RTX 3060 (SM86) uses int8 instead.
6. **Model choice beats flag tuning** for both quality and cost (×3–7 differences).
7. **Every optimization has a regime.** Speculation helps idle GPUs and hurts busy ones; int8 KV helps only when memory is the bottleneck.
8. **Format ≠ truth.** Structured output and tool calls still need validation.

## 10. Roadmap

- [ ] Rerun E1 properly (512 / 2048 / 8192), especially for 3B/7B
- [ ] Longer capacity runs; caps 48 and 96
- [ ] Load test through the gateway with a raised rate limit
- [ ] Cloud deployment: HTTPS, CI/CD (build → registry → deploy), cost per 1M tokens
- [ ] Multi-GPU: replicas behind a load balancer, then tensor parallel for a larger model
- [ ] **Track 2:** my own mini inference engine (paged KV, scheduler, prefix cache), benchmarked against vLLM

---

**Stack:** vLLM 0.36.0 · PyTorch · Qwen2.5 (0.5B / 3B-AWQ / 7B-AWQ) · FastAPI · Docker Compose ·
Prometheus 3.1 · Grafana 11.4 · PEFT · NVIDIA RTX 3060 12 GB · Ryzen 7 9700X
