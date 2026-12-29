"""
=============================================================================
EXPERIMENT E14: KV cache precision (16-bit vs 8-bit)
=============================================================================
Phase       5 (tuning), memory
Status      DONE (2026-12-29), with int8 instead of fp8 (fp8 not supported on this GPU)

QUESTION
    If K and V are stored in 8 bits (fp8) instead of 16, do twice as many
    tokens of conversation fit? Does that let more long conversations run at
    once? What does it cost in speed and in answer quality?

WHY
    On the 7B (4-bit) the KV cache holds only ~59,000 tokens (56 KB per token),
    about 14 full-length conversations. Long prompts run out of KV memory long
    before the GPU runs out of compute. fp8 halves the bytes per token.
    The RTX 3060 has no native fp8 math, so vLLM must convert on every read,
    and may pick a different attention kernel than usual (FlashAttention 2
    cannot read fp8 KV); finding out which is part of the experiment.

HYPOTHESIS
    * KV tokens: ~59k -> ~118k
    * long prompts at 32 users: with 16-bit only ~18 fit at once, the rest wait;
      with fp8 nearly all 32 run -> higher throughput, much lower TTFT
    * one user: slightly slower per token (conversion + a different kernel)
    * answers: mostly identical, a few may change slightly

SERVER (run this file once per profile)
    q7b_awq     7B, KV 16-bit, FlashAttention kernel (default)   ->  ./deploy/serve.sh q7b_awq
    q7b_triton  7B, KV 16-bit, Triton kernel (control)           ->  ./deploy/serve.sh q7b_triton
    q7b_kvint8  7B, KV 8-bit INTEGER, Triton kernel              ->  ./deploy/serve.sh q7b_kvint8
    q7b_kvfp8   7B, KV 8-bit fp8, Triton kernel   (FAILS on this GPU, kept for the record)

    What happened with fp8 on the RTX 3060 (compute capability 8.6):
      1. automatic kernel choice (FlashInfer) -> "Could not find nvcc": it compiles
         kernels for this GPU at startup and needs the CUDA compiler
      2. Triton kernel -> "FP8 KV cache is not supported ... requires SM89+":
         fp8 needs RTX 40-series (Ada) or newer hardware
      -> switched to int8_per_token_head: 8-bit INTEGERS with one scale per token and
         head, which this GPU supports. Same memory saving (1 byte per number).
    The Triton 16-bit control separates the effect of the KERNEL from the effect of 8 bits.

WHAT IT DOES
    startup   KV cache size and the attention kernel chosen (from bench/logs/server_<profile>.log)
    quality   8 fixed questions, greedy; on the second profile, compares answers to the first
    single    1 user, 256 in / 128 out                -> cost per token
    long32    32 users at once, 3,000-token prompts, 200 out   -> memory pressure test
              (watch "server side: peak running / peak waiting": how many fit at once)

RESULT (2026-12-29)
                                 default      control      8-bit int
                                 16-bit FA    16-bit Triton 8-bit Triton
    KV cache tokens               59,392       50,176        97,280   (1.94x the control)
    full 4,096-token chats         14.5         12.3          23.8
    answers identical to default    -           8/8           3/8 (the 5 others: same meaning, different wording)
    1 user, time per token        14.46 ms     14.27 ms      14.28 ms (no measurable cost)
    32 users x 3,000-token prompts:
      running at once (peak / avg)  19 / 15.2   16 / 12.9     31 / 22.7
      median wait for first word    34.7 s      38.3 s        8.5 s   (4.5x shorter)
      p99 wait for first word       62 s        61 s          59 s
      typing, per token             174 ms      139 ms        288 ms  (more users share each step)
      total throughput              93 tok/s    95 tok/s      96 tok/s
      whole test took               137 s       135 s         133 s

    * 8-bit KV nearly doubles conversation memory, so nearly all 32 long
      conversations run at once instead of ~16 -> the typical user starts
      getting an answer 4.5x sooner.
    * Total work does not change (same throughput, same total time, same p99):
      the GPU's compute is the real limit for 64 x 3,000-token prompts. The
      extra memory decides WHO waits, not how much gets done.
    * Each user types ~2x slower because twice as many share every step.
    * Quality: small wording changes from rounding, meaning unchanged in the 8 checks.
    * Hardware lesson: fp8 KV is NOT available on the RTX 3060 (needs SM89+, or the
      CUDA compiler for FlashInfer); int8 per token-head works and saves the same memory.
    * The Triton kernel itself costs ~15% of KV space vs FlashAttention.
=============================================================================
"""
import json
import re
from openai import OpenAI
from runner import BENCH, require_server, run, server_model

profile = require_server("q7b_awq", "q7b_triton", "q7b_kvfp8", "q7b_kvint8")
model = server_model()

# ---------- startup facts ----------
log = BENCH / "logs" / f"server_{profile}.log"
if log.exists():
    text = log.read_text(errors="ignore")
    kv = re.findall(r"GPU KV cache size: ([\d,]+) tokens", text)
    conc = re.findall(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", text)
    attn = re.findall(r"attention \|\s+\d+ \| (\S+)", text)
    print(f"startup facts for '{profile}':  KV cache {kv[-1] if kv else '?'} tokens · "
          f"max full-length conversations {conc[-1][1] if conc else '?'} · attention kernel {attn[-1] if attn else '?'}")

# ---------- quality: same questions, compare between profiles ----------
QUESTIONS = ["What is the capital of Australia? Answer in one sentence.",
             "Name three famous landmarks in Osaka, Japan, with one short sentence each.",
             "How does pedaling make a bicycle move forward? Answer in 2-3 sentences.",
             "I have 3 boxes with 12 apples each and I eat 7 apples. How many are left?",
             "A train leaves at 9:40 and the trip takes 2 hours 35 minutes. When does it arrive?",
             "Write a short Python function is_palindrome(s) that ignores case and spaces.",
             "Explain what a database index is in two sentences.",
             "Translate into French: 'The weather is nice today, let's go to the park.'"]
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
answers = [client.chat.completions.create(model=model, temperature=0, max_tokens=200,
                                          messages=[{"role": "user", "content": q}]).choices[0].message.content
           for q in QUESTIONS]
(BENCH / f"e14_answers__{profile}.json").write_text(json.dumps(answers, indent=1))
other = BENCH / "e14_answers__q7b_awq.json"           # always compare with the default 16-bit server
if profile != "q7b_awq" and other.exists():
    prev = json.loads(other.read_text())
    same = sum(a == b for a, b in zip(answers, prev))
    print(f"quality: {same}/{len(QUESTIONS)} answers IDENTICAL to the default server (q7b_awq)")
    for q, a, b in zip(QUESTIONS, answers, prev):
        if a != b:
            print(f"   differs: {q[:50]}\n      this run : {a[:110]!r}\n      other run: {b[:110]!r}")

# ---------- speed ----------
run("e14", "single", ["--max-concurrency", "1", "--num-prompts", "20"])
run("e14", "long32", ["--max-concurrency", "32", "--num-prompts", "64"],
    workload=["--dataset-name", "random", "--random-input-len", "3000",
              "--random-output-len", "200", "--ignore-eos"])
