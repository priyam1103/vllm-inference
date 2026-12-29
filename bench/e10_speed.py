"""
=============================================================================
EXPERIMENT E10 (part 2): Structured output, what does it cost in speed?
=============================================================================
Phase       5 (tuning), generation features
Status      DONE (2026-12-29, 0.5B)

QUESTION
    Forcing a JSON schema means computing, at every step, which tokens are
    allowed. How much slower does that make generation, for 1 user and 16?

HYPOTHESIS
    Small cost per token (the mask is computed on the CPU, overlapped with
    the GPU). The first request with a new schema is slower (compiling it).
    Answers may get SHORTER with the schema (no "Sure! Here's the JSON"),
    so time per REQUEST can even improve.

WORKLOAD
    the 30 extraction prompts from bench/data/extract.jsonl, greedy, up to 150 tokens
    free     the prompt asks for JSON
    schema   same + the JSON schema enforced by the server (structured_outputs.json)

RUNS
    free_c1, schema_c1      1 user at a time, 30 requests
    free_c16, schema_c16    16 users at a time, 96 requests

WHAT TO COMPARE
    TPOT p50 (cost per token), output tokens per request, E2E per request, TTFT

SERVER
    any of tuned / q3b_awq / q7b_awq  ->  ./deploy/serve.sh <profile>

HOW TO RUN
    Terminal 2:  python bench/e10_speed.py
    Notebook:    comparison cell with EXPERIMENT = "e10"

RESULT (2026-12-29, 0.5B model)
    run          TPOT p50   tokens per answer   requests/s
    free_c1       4.0 ms         42.9              5.58
    schema_c1     4.0 ms         39.0              6.11   (+9%)
    free_c16      5.2 ms         42.8             63.4
    schema_c16    5.3 ms         39.1             69.3   (+9%)

    * The masking cost per token is too small to measure (4.0 vs 4.0 ms).
    * Answers got ~9% shorter (no ```json fences), so requests finished ~9% faster.
      Enforcing the format made serving slightly CHEAPER here.
=============================================================================
"""
import json
from runner import require_server, run

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"},
                   "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                   "amount": {"type": "number"}},
    "required": ["name", "date", "amount"],
    "additionalProperties": False,
}

require_server("tuned", "q3b_awq", "q7b_awq")

PROMPTS = ["--dataset-name", "custom", "--dataset-path", "bench/data/extract.jsonl",
           "--custom-output-len", "150", "--temperature", "0"]
SCHEMA_BODY = ["--extra-body", json.dumps({"structured_outputs": {"json": SCHEMA}})]

run("e10", "free_c1",    ["--max-concurrency", "1",  "--num-prompts", "30"], workload=PROMPTS)
run("e10", "schema_c1",  ["--max-concurrency", "1",  "--num-prompts", "30", *SCHEMA_BODY], workload=PROMPTS)
run("e10", "free_c16",   ["--max-concurrency", "16", "--num-prompts", "96"], workload=PROMPTS)
run("e10", "schema_c16", ["--max-concurrency", "16", "--num-prompts", "96", *SCHEMA_BODY], workload=PROMPTS)
