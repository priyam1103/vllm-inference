# vLLM learning map

Everything worth knowing to run vLLM well in production, grouped into 15 areas.
Status: ✅ learned and measured · 🟡 touched (concept only, or partly) · ⬜ not yet.
"3060?" = can it be tried on a single RTX 3060 (12 GB).

Flags were checked against the installed vLLM 0.36.

---

## Who does what: vLLM builds it, you decide the settings

vLLM already implements every engine feature below. Your job is never to build
them, only to decide whether each is on and how it is set, then measure.

| Kind | Examples | What you do |
|---|---|---|
| **A. Always on, nothing to set** | continuous batching, paged KV blocks, kernel fusion, preemption | understand it, so you can read logs and metrics |
| **B. On by default, can be switched off** | chunked prefill, prefix caching, CUDA graphs, torch.compile | usually leave on; switch off only to measure what it is worth, or to debug |
| **C. Default value you may tune** | batch cap (`--max-num-seqs`, 256), step budget (`--max-num-batched-tokens`), memory share (`--gpu-memory-utilization`), `--max-model-len`, block size | measure with your traffic, change one at a time (E1, E3) |
| **D. Off by default, turn on if your use case needs it** | quantized models, speculative decoding, KV cache in FP8, multi-LoRA, tool calling, structured output, priority scheduling, built-in API key | decide by use case, then measure the cost |
| **E. Not in vLLM, you build it around the server** | real authentication, rate limits per user, chat history, routing across servers, autoscaling, dashboards, Docker/Kubernetes | phases 6–7 |

What we did so far with these:
* batch cap (C): measured, **changed 256 → 64** (`tuned` profile)
* step budget (C): measured, **no effect, kept default**
* chunked prefill (B): **left on** (default), studied its effect in E1/E2
* prefix caching (B): **left on**, measured 74% reuse in chat

---

## 1. How the engine is built (architecture)

| Concept | What it is | Status |
|---|---|---|
| API server process | HTTP, chat template, tokenizing, turning tokens into text, streaming | ✅ |
| EngineCore process | the scheduler + driving the GPU, in its own process | ✅ (seen in `top`) |
| Scheduler | decides every step who runs, who waits, who gets KV blocks | ✅ |
| Model runner / workers | runs the forward pass on each GPU | 🟡 |
| Request lifecycle | arrive → queue → prefill (chunked) → decode → finish → free blocks | ✅ |
| Offline vs online mode | `LLM()` in Python vs `vllm serve` over HTTP | ✅ |

## 2. Memory and the KV cache

| Concept | Flags | Status | 3060? |
|---|---|---|---|
| How GPU memory is split (weights / activations / CUDA graphs / KV) | `--gpu-memory-utilization`, `--kv-cache-memory` | ✅ | yes |
| Longest allowed conversation | `--max-model-len` | ✅ | yes |
| Paged KV cache, blocks, block tables | `--block-size` | ✅ | yes |
| Preemption when blocks run out (recompute) | (automatic) | 🟡 | yes |
| KV cache in lower precision (more users fit) | `--kv-cache-dtype int8_per_token_head` (fp8 needs SM89+) | ✅ E14: 1.94x KV tokens, 4.5x shorter median wait | int8 yes, fp8 no |
| Offloading weights / KV to CPU RAM | `--cpu-offload-gb`, KV offload connectors | ⬜ | yes |

## 3. Scheduling and batching

| Concept | Flags | Status | 3060? |
|---|---|---|---|
| Continuous batching | (always on) | ✅ | yes |
| Batch cap (users per step) | `--max-num-seqs` | ✅ E3 | yes |
| Per-step token budget | `--max-num-batched-tokens` | ✅ E1 | yes |
| Chunked prefill | `--enable-chunked-prefill` | ✅ | yes |
| Limiting very long prompts per step | `--long-prefill-token-threshold` | ⬜ | yes |
| Priority scheduling (VIP requests first) | `--scheduling-policy priority` | ⬜ | yes |
| Async scheduling (CPU prepares next step while GPU runs) | `--async-scheduling` | ⬜ | yes |

## 4. Execution speed (making each step fast)

| Concept | Flags | Status | 3060? |
|---|---|---|---|
| CUDA graphs (record once, replay) | `--enforce-eager` turns them off | ✅ E12: 0.5B 44% faster per token, 7B 8% | yes |
| torch.compile / compilation levels | `-O`, `--compilation-config` | 🟡 | yes |
| Kernel fusion (qkv, gate+up merged) | (automatic) | ✅ seen in log | — |
| Attention backends (FlashAttention, FlashInfer, Triton) | `VLLM_ATTENTION_BACKEND` env var | 🟡 | yes |
| Memory-bound vs compute-bound decode | — | ✅ | — |

## 5. Caching across requests

| Concept | Flags | Status | 3060? |
|---|---|---|---|
| Prefix caching (reuse identical starts) | `--enable-prefix-caching` (default on) | ✅ | yes |
| Hit-rate metrics | `vllm:prefix_cache_hits/queries` | ✅ | yes |
| Cache isolation between customers | `cache_salt` in requests | 🟡 | yes |
| Cache effects in benchmarks (fresh seeds!) | — | ✅ E1 lesson | — |

## 6. Quantization (smaller numbers → bigger models fit, faster reads)

| Concept | Flags | Status | 3060? |
|---|---|---|---|
| Weight quantization: AWQ, GPTQ (4-bit), FP8, bitsandbytes, GGUF | `--quantization`, or pre-quantized model | ✅ E8 (served 3B and 7B AWQ) | yes (AWQ/GPTQ 4-bit) |
| Quality vs speed vs memory trade-off | — | ✅ E8: quality 5.5 → 7.5/8, throughput ÷3 (3B), ÷7 (7B) | yes |
| KV memory per token grows with model size (12 / 36 / 56 KB) | — | ✅ | — |
| KV cache quantization | `--kv-cache-dtype` | ✅ E14 (int8; fp8 unsupported on 3060) | int8 only |

## 7. Speculative decoding (several tokens per step)

| Concept | Flags | Status | 3060? |
|---|---|---|---|
| n-gram / prompt lookup | `--speculative-config '{"method":"ngram",...}'` | ✅ E9: 2.5x faster on rewrites (1 user) | yes |
| Draft model | `--speculative-config '{"method":"draft_model","model":...}'` | ✅ E9: 1.5x on rewrites, slower on chat (draft too slow) | yes (needs identical vocab) |
| EAGLE / MTP heads | `--speculative-config` | 🟡 concept | maybe |
| Acceptance rate; why it helps 1 user but can hurt many | spec-decode metrics | ✅ E9: up to 3x slower with 16 users | yes |

## 8. Generation features (what the API can do)

| Concept | Where | Status | 3060? |
|---|---|---|---|
| Sampling: temperature, top_p, top_k, min_p, seed | request | ✅ | yes |
| Penalties, stop sequences, max_tokens, finish_reason | request | 🟡 | yes |
| n / multiple answers, logprobs | request | ⬜ | yes |
| Chat templates, default system prompt | model files, `--chat-template` | ✅ | yes |
| Structured output (force valid JSON / a schema) | `response_format`, `--structured-outputs-config` | ✅ E10: 0/30 → 30/30 usable, no speed cost | yes |
| Tool / function calling | `--enable-auto-tool-choice --tool-call-parser hermes` | ✅ E11: 0.5B 12/18, 3B 17/18, 7B 17/18 | yes (Qwen supports it) |
| Reasoning models (separate "thinking" text) | `--reasoning-parser` | ⬜ | with a reasoning model |

## 9. Serving many models or adapters

| Concept | Flags | Status | 3060? |
|---|---|---|---|
| Model naming | `--served-model-name` | ⬜ | yes |
| Multi-LoRA (many fine-tunes on one base model) | `--enable-lora`, `--max-loras`, `--lora-modules` | ✅ E13: 3 adapters on one base, +30% per token | yes |
| Embedding / reranking models | `/v1/embeddings`, pooling models | ⬜ | yes |
| Vision-language (multimodal) models | images in chat messages | ⬜ | small models only |

## 10. Multi-GPU and scale-out (theory on one GPU)

| Concept | Flags | Status | 3060? |
|---|---|---|---|
| Tensor parallel (split each layer across GPUs) | `--tensor-parallel-size` | ⬜ | no |
| Pipeline parallel (split layers into stages) | `--pipeline-parallel-size` | ⬜ | no |
| Data parallel (copies of the model) | `--data-parallel-size` | ⬜ | no |
| Expert parallel (Mixture-of-Experts models) | `--enable-expert-parallel` | ⬜ | no |
| Prefill/decode disaggregation (separate GPUs) | `--kv-transfer-config`, llm-d, Dynamo | 🟡 concept (E2 interference) | no |

## 11. Benchmarking methodology

| Concept | Status |
|---|---|
| `vllm bench serve`, random datasets, `--ignore-eos` | ✅ |
| Closed loop (`--max-concurrency`) vs open loop (`--request-rate`) | ✅ E2 |
| TTFT / TPOT / ITL, p50 vs p99 | ✅ |
| SLOs, capacity = highest rate that passes | ✅ E2b |
| Fresh seeds, repeats, one change at a time | ✅ |
| Goodput (requests/s that meet the SLO) | ⬜ (`--goodput`) |
| Realistic datasets (ShareGPT, shared-prefix traffic) | ⬜ |
| `vllm bench throughput` / `latency` (offline) | ⬜ |

## 12. Observability

| Concept | Status | 3060? |
|---|---|---|
| `/metrics`: running, waiting, KV usage, cache hits | ✅ | yes |
| Prometheus + Grafana dashboards | ⬜ | yes (phase 6) |
| Request logging | ⬜ (`--enable-log-requests`) | yes |
| Tracing (OpenTelemetry) | ⬜ (`--otlp-traces-endpoint`) | yes |
| Profiling GPU kernels (torch profiler, Nsight) | ⬜ | yes |

## 13. Production deployment

| Concept | Status | 3060? |
|---|---|---|
| Docker image (`vllm/vllm-openai`) | ⬜ | yes (phase 6) |
| Health checks, readiness, startup time | 🟡 | yes |
| Built-in API key (and its limits) | ⬜ (`--api-key`) | yes |
| Gateway: auth, rate limits, routing | ⬜ | yes (phase 6) |
| Kubernetes, Helm, autoscaling on queue length / KV usage | ⬜ | theory (production-stack) |
| Cache-aware routing across replicas | ⬜ | theory |
| Rolling updates, fast model loading | ⬜ | theory |
| Cost per 1M tokens | ⬜ | yes (phase 7) |

## 14. Model choice (decided by the model, not by flags)

| Concept | Status |
|---|---|
| Size vs quality (0.5B makes things up) | ✅ seen |
| Context length limits | ✅ |
| GQA / MLA: how architecture sets KV size per token | 🟡 |
| Mixture-of-Experts models: big but fast | ⬜ |

## 15. Debugging and failure modes

| Concept | Status |
|---|---|
| Out-of-memory at startup (memory utilization, max-model-len) | ⬜ |
| Preemption warnings in logs | ⬜ |
| Wrong chat template → bad answers | 🟡 |
| Requests rejected for being too long | ⬜ |
| Version changes breaking scripts (seen with transformers) | ✅ |

---

## Suggested order (highest value first)

1. ~~**Quantization (E8)**~~ ✅ done 2026-12-29.
2. **CUDA graphs on/off (E4):** measure what the default is worth.
3. ~~**Speculative decoding (E9)**~~ ✅ done 2026-12-29.
4. **Prefix caching with chat traffic + block size (E5, E6).**
5. **Structured output and tool calling:** what real apps need from the API.
6. **Multi-LoRA serving:** many fine-tuned variants on one GPU.
7. **Priority scheduling, async scheduling, KV cache dtype.**
8. **Packaging (phase 6):** Docker, gateway with API key, Prometheus + Grafana.
9. **Theory without the hardware:** tensor/pipeline/data/expert parallel, disaggregated serving, Kubernetes autoscaling and cache-aware routing.
