"""
=============================================================================
EXPERIMENT E10 (part 1): Structured output, reliability and correctness
=============================================================================
Phase       5 (tuning), generation features
Status      DONE for the 0.5B (2026-12-29); 3B / 7B optional

QUESTION
    If we only ASK for JSON (or one label), how often is the output usable by
    a program? If the server FORCES the format (constrained decoding), does it
    become 100% valid, and does the content stay correct?

WHY
    Apps need exact formats. Instructions alone are unreliable (the 7B wrapped
    JSON in ```json fences in E8). Constrained decoding blocks every token
    that would break the format, so the output is valid by construction.
    It guarantees FORMAT, not TRUTH: content still depends on the model.

TESTS (test data built by bench/data/make_e10_data.py, greedy, temperature 0)
    extraction    30 messages -> {"name", "date" (YYYY-MM-DD), "amount" (number)}
        free         the prompt asks for JSON
        schema       same prompt + response_format json_schema (server enforces it)
    classification  24 reviews -> exactly "positive" | "negative" | "neutral"
        free         the prompt asks for one word
        choice       same prompt + structured_outputs choice list

WHAT IS MEASURED
    strict valid   output usable AS IS (json.loads works and matches the schema / exact label)
    lenient valid  usable after the clean-up apps often write (strip ``` fences, take the
                   {...} part, lowercase and strip punctuation)
    correct        all fields equal the right answer
    ms/request     average time per request

SERVER (run once per model)
    tuned (0.5B) · q3b_awq (3B) · q7b_awq (7B)   ->  ./deploy/serve.sh <profile>

HOW TO RUN
    Terminal 2:  python bench/e10_structured.py
    Results also saved to bench/e10_quality__<profile>.md (with failure examples)

RESULT (2026-12-29, 0.5B model)
    test                     strict valid   lenient valid   correct
    extraction, free             0/30           26/30        25/30
    extraction, schema          30/30           30/30        26/30
    classification, free         2/24           24/24        24/24
    classification, choice      24/24           24/24        24/24

    * Just asking: NOT ONE extraction output was usable as is. The model always
      wrapped the JSON in ```json fences; 4 more were broken even after clean-up.
      Labels came back capitalized ("Positive"), so exact matching failed 22/24.
    * Forcing the format: 100% usable, every model call, no clean-up code needed.
    * Format is not truth: with the schema, 4 extractions were still WRONG, with
      perfectly formatted dates: "15 January 2026" -> "1501-01-20",
      "30/09/2026" -> "3009-09-20", "1 Dec 2026" -> "2026-12-31".
      The schema forced the YYYY-MM-DD shape; the small model got the meaning wrong.
=============================================================================
"""
import json
import re
import time
from openai import OpenAI
from runner import BENCH, require_server, server_model

SCHEMA = {
    "type": "object",
    "properties": {
        "name":   {"type": "string"},
        "date":   {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "amount": {"type": "number"},
    },
    "required": ["name", "date", "amount"],
    "additionalProperties": False,
}
LABELS = ["positive", "negative", "neutral"]

profile = require_server("tuned", "q3b_awq", "q7b_awq")
model = server_model()
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
extract = [json.loads(l) for l in open(BENCH / "data" / "extract.jsonl")]
reviews = [json.loads(l) for l in open(BENCH / "data" / "reviews.jsonl")]


def ask(prompt, max_tokens, **extra):
    t = time.perf_counter()
    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                       temperature=0, max_tokens=max_tokens, **extra)
    return r.choices[0].message.content or "", (time.perf_counter() - t) * 1000


def check_json(text, truth):
    """(strict valid, lenient valid, correct)"""
    def parse(s):
        try:
            d = json.loads(s)
        except ValueError:
            return None
        ok = (isinstance(d, dict) and set(d) == {"name", "date", "amount"}
              and isinstance(d["name"], str) and isinstance(d["amount"], (int, float))
              and isinstance(d["date"], str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d["date"]))
        return d if ok else None
    strict = parse(text.strip())
    m = re.search(r"\{.*\}", text, re.S)                       # typical app clean-up
    lenient = strict or (parse(m.group(0)) if m else None)
    d = lenient
    correct = bool(d and d["name"].strip().lower() == truth["name"].lower()
                   and d["date"] == truth["date"] and abs(d["amount"] - truth["amount"]) < 0.01)
    return strict is not None, lenient is not None, correct


def check_label(text, truth):
    strict = text.strip() in LABELS
    clean = text.strip().strip(".!\"'` \n").lower()
    lenient = clean in LABELS
    return strict, lenient, lenient and clean == truth


def run_task(name, items, make_prompt, check, max_tokens, **extra):
    s = l = c = 0; total_ms = 0.0; fails = []
    for it in items:
        text, ms = ask(make_prompt(it), max_tokens, **extra)
        sv, lv, ok = check(text, it)
        s += sv; l += lv; c += ok; total_ms += ms
        if not (sv and ok) and len(fails) < 3:
            fails.append(text.strip()[:200])
    n = len(items)
    print(f"{name:<24} strict valid {s:>2}/{n}   lenient valid {l:>2}/{n}   correct {c:>2}/{n}   {total_ms / n:6.0f} ms/request")
    return name, s, l, c, n, total_ms / n, fails


print(f"model: {model}  (profile {profile})\n")
results = [
    run_task("extraction, free", extract, lambda it: it["prompt"], check_json, 150),
    run_task("extraction, schema", extract, lambda it: it["prompt"], check_json, 150,
             response_format={"type": "json_schema", "json_schema": {"name": "payment", "schema": SCHEMA}}),
    run_task("classification, free", reviews,
             lambda it: f"Classify the sentiment of this review as positive, negative or neutral. "
                        f"Answer with one word.\n\nReview: {it['review']}",
             lambda t, it: check_label(t, it["label"]), 10),
    run_task("classification, choice", reviews,
             lambda it: f"Classify the sentiment of this review as positive, negative or neutral. "
                        f"Answer with one word.\n\nReview: {it['review']}",
             lambda t, it: check_label(t, it["label"]), 10,
             extra_body={"structured_outputs": {"choice": LABELS}}),
]

lines = [f"# E10 structured output: profile `{profile}`, model `{model}`\n",
         "| test | strict valid | lenient valid | correct | ms/request |", "|---|---|---|---|---|"]
for name, s, l, c, n, ms, _ in results:
    lines.append(f"| {name} | {s}/{n} | {l}/{n} | {c}/{n} | {ms:.0f} |")
for name, *_, fails in results:
    if fails:
        lines.append(f"\n## Examples that were invalid or wrong: {name}\n")
        lines += [f"- `{f}`" for f in fails]
out = BENCH / f"e10_quality__{profile}.md"
out.write_text("\n".join(lines) + "\n")
print(f"\nsaved {out.relative_to(BENCH.parent)}")
