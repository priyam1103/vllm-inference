# Project: Deploy an open-source LLM end to end

**Goal:** take one open-source model, serve it as a real API on my RTX 3060, use it from an app,
load-test it, tune it, package it, and (optionally) run it in the cloud. Finish with a written
result: *"On an RTX 3060, this model serves X users at Y tokens/s with Z ms time-to-first-token."*

**Model:** `Qwen/Qwen2.5-0.5B-Instruct` (already downloaded, ~1 GB). Later: a quantized bigger model.
**Engine:** vLLM (the production engine whose internals we built by hand in steps 1–12).

## How we work

- **I run every command myself.** I work out what the output means and what to try next.
- **Theory first** for each phase, then small steps (one command or 5–20 lines of code at a time).
- **Predict, run, compare.** Before each run, guess the result.
- **Write results down** in `results/` as we go (numbers, configs, screenshots of plots).

## Phases

| # | Phase | I will… | Uses what I learned | Done when… |
|---|---|---|---|---|
| 1 ✅ | **Run vLLM locally** | install vLLM in its own env (`.vllm`), run one prompt from Python, then start `vllm serve` | steps 1–4, 7, 10 (read the startup log: KV cache size, `# GPU blocks`, CUDA graphs) | `curl localhost:8000/v1/models` answers |
| 2 ✅ | **Call the API** | send requests with `curl`, then the Python `openai` client, then streaming; change temperature / max_tokens / stop | prefill vs decode, TTFT (steps 3, 11) | I can stream an answer and measure its TTFT and tokens/s by hand |
| 3 ✅ | **Build a tiny chat app** | a CLI chat that keeps history and a system prompt; watch `/metrics` for prefix-cache hits | application layer vs engine; history resend → prefix caching (step 11) | multi-turn chat works and I can see cache hits growing |
| 4 ✅ | **Load-test it** | run `vllm bench serve` at 1, 8, 32, 128 concurrent users; record TTFT (p50/p99), inter-token latency, throughput; plot | batching and continuous batching (steps 8–9) | a table + plot of latency vs throughput on my GPU |
| 5 ✅ | **Tune it (one flag at a time)** | measure the effect of: `--max-num-seqs`, `--gpu-memory-utilization` / `--max-model-len`, prefix caching on/off, `--enforce-eager` vs CUDA graphs, n-gram speculative decoding, a quantized (AWQ/GPTQ) larger model | steps 5, 7, 8, 10–12, and 13 (quantization) | a "best config" with numbers that justify each flag |
| 6 ✅ | **Package it** | run vLLM from the official Docker image; add a health check; put a small gateway in front (API key + rate limit); optional Prometheus/Grafana dashboard | gateway vs engine vs model layers | `docker run` brings the whole service up; requests without a key are refused |
| 7 | **(Optional) Cloud** | rent one cloud GPU, run the same Docker command, call it over the internet, work out cost per 1M tokens | same as 6, on someone else's GPU | a public endpoint answers; cost estimate written down |
| 8 ✅ | **Write-up** | a short report: setup, numbers, chosen config, what each optimization gave, lessons | everything | `results/REPORT.md` exists |

Rough pace: phases 1–3 ≈ 1 session each, phase 4–5 ≈ 2 sessions, phase 6 ≈ 1–2, phase 7 optional.

## Track 2: my own mini engine (written by me)

A real Python project (not a notebook), typed by me, one module at a time: design first, then code,
then a small test for each module
before moving on. Reference when stuck: nano-vllm (github.com/GeeeekExplorer/nano-vllm).

```
mini-engine/
├── model.py         ← Qwen forward pass by hand            (notebook 10c)
├── kv_cache.py      ← page pool, free list, block tables   (10a)
├── attention.py     ← paged attention                      (10b)
├── scheduler.py     ← waiting/running, join/leave, preempt (9b, 10a)
├── prefix_cache.py  ← chained hashes, refcounts, LRU       (11b)
├── engine.py        ← the step loop                        (10c)
├── server.py        ← HTTP API, same format as vLLM        (step 16)
└── bench.py         ← same load test against my engine and vLLM
```

Finish line: benchmark my engine vs vLLM on the same workload and explain the gap.

## Order

1. **Track 1, phases 1–2:** run vLLM, call its API → get target numbers.
2. **Track 2:** build the mini engine module by module.
3. **Track 1, phase 4 for both:** load-test my engine and vLLM side by side.
4. **Track 1, phases 3, 5–8:** chat app, tuning, Docker, cloud, write-up.

## Where the remaining course steps fit

| Course step | Covered in |
|---|---|
| 12c draft-model speculative decoding | phase 5 (vLLM `--speculative-config` with a draft model) |
| 13 quantization (weights + KV) | phase 5 (quantized bigger model; KV dtype if supported on Ampere) |
| 14 attention kernels | phase 5 (attention backend / eager vs graphs) |
| 16 HTTP server + benchmark | phases 1–4 (vLLM's server; optionally benchmark my own 10c engine against it) |
| bonus Triton kernel | after the project, if I want to go deeper |

## Folder layout (as we go)

```
inference-engineering/
├── step1_one_token.ipynb   ← course notebook (steps 1–12)
├── PROJECT_PLAN.md         ← this file
├── .vllm/                  ← vLLM environment (phase 1)
├── app/                    ← chat app (phase 3), gateway (phase 6)
├── bench/                  ← load-test scripts and raw outputs (phases 4–5)
├── deploy/                 ← Dockerfile / docker-compose (phase 6)
└── results/                ← tables, plots, REPORT.md
```

## Before starting phase 1

- Shut down the Jupyter kernel (it holds GPU memory; vLLM needs ~90% of it).
- Check free disk space for vLLM + its PyTorch (several GB).
