"""
=============================================================================
EXPERIMENT E8 (part 1): Answer quality, same questions for every model
=============================================================================
Phase       5 (tuning), model choice / quantization
Status      DONE (2026-12-29)

QUESTION
    How much better are the answers of a bigger 4-bit model, compared with the
    0.5B model in 16-bit?

WHY
    Throughput numbers are meaningless if the answers are wrong. The 0.5B model
    invents facts (e.g. landmarks that don't exist). A 4-bit 3B or 7B model uses
    a similar or slightly larger amount of memory but has far more knowledge.

WHAT IT DOES
    Sends the same 8 questions to whatever model the server is running,
    one at a time, greedy (temperature 0, so the answer is repeatable).
    Saves questions + answers + timing to bench/e8_quality__<profile>.md,
    so the models can be compared side by side afterwards.

    The questions test: facts, a known trap (Sydney vs Canberra), knowledge
    the 0.5B model got wrong before (Osaka landmarks, how a bicycle works),
    arithmetic, time arithmetic, code, strict JSON output, translation.

SERVER (run once per model)
    tuned     (0.5B, 16-bit)    ->  ./deploy/serve.sh tuned
    q3b_awq   (3B, 4-bit AWQ)   ->  ./deploy/serve.sh q3b_awq
    q7b_awq   (7B, 4-bit AWQ)   ->  ./deploy/serve.sh q7b_awq

HOW TO RUN
    Terminal 2:  python bench/e8_quality.py
    Then open the three bench/e8_quality__*.md files side by side.

RESULT (2026-12-29)
    question       0.5B 16-bit               3B 4-bit                   7B 4-bit
    Canberra       ok                        ok                         ok
    Osaka          2 of 3 invented           all real                   real, but one invented detail
                                                                        ("giant Gundam" in Dotonbori)
    bicycle        ok, ignored length        ok, followed length        best explanation (Newton's 3rd law)
    3x12-7         ok                        ok                         ok
    9:40+2h35      WRONG (11:15)             ok (12:15)                 ok (12:15)
    code           ok                        ok, one wrong example      ok, cleanest
    strict JSON    ok ("Paris, France")      perfect                    wrapped in ```json fences
                                                                        (breaks a strict JSON parser)
    French         slightly off              natural                    natural
    score          ~5.5 / 8                  ~7.5 / 8                   ~7 / 8

    * The big jump is 0.5B -> 3B: no more invented landmarks, correct reasoning.
    * 8 easy questions are not enough to separate 3B from 7B; a harder or
      larger test set would be needed. Bigger is not automatically better on
      every task (7B broke the strict-JSON instruction).
    * For JSON that must always parse, use vLLM's structured output
      (response_format) instead of trusting the instruction.
=============================================================================
"""
import time
from openai import OpenAI
from runner import BENCH, require_server, server_model

QUESTIONS = [
    ("fact / trap",   "What is the capital of Australia? Answer in one sentence."),
    ("knowledge",     "Name three famous landmarks in Osaka, Japan, with one short sentence each."),
    ("explanation",   "How does pedaling make a bicycle move forward? Answer in 2-3 sentences."),
    ("arithmetic",    "I have 3 boxes with 12 apples each and I eat 7 apples. How many are left? Show the steps briefly."),
    ("time math",     "A train leaves at 9:40 and the trip takes 2 hours 35 minutes. What time does it arrive? Answer with just the time."),
    ("code",          "Write a short Python function is_palindrome(s) that ignores case and spaces."),
    ("strict JSON",   'Return ONLY a JSON object with keys "landmark", "city" and "country" for the Eiffel Tower.'),
    ("translation",   "Translate into French: 'The weather is nice today, let's go to the park.'"),
]

profile = require_server("tuned", "q3b_awq", "q7b_awq")
model = server_model()
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

lines = [f"# E8 quality: profile `{profile}`, model `{model}`\n"]
for kind, question in QUESTIONS:
    t = time.perf_counter()
    reply = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": question}],
        temperature=0, max_tokens=250)
    ms = (time.perf_counter() - t) * 1000
    answer = reply.choices[0].message.content.strip()
    tokens = reply.usage.completion_tokens
    print(f"\n[{kind}] {question}\n→ {answer}\n   ({tokens} tokens, {ms:.0f} ms)")
    lines.append(f"## {kind}\n**Q:** {question}\n\n{answer}\n\n_{tokens} tokens, {ms:.0f} ms_\n")

out = BENCH / f"e8_quality__{profile}.md"
out.write_text("\n".join(lines))
print(f"\nsaved {out.relative_to(BENCH.parent)}")
