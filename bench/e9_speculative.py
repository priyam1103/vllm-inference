"""
=============================================================================
EXPERIMENT E9: Speculative decoding on the 7B model
=============================================================================
Phase       5 (tuning), decoding family
Status      DONE (2026-12-29)

QUESTION
    How much faster does the 7B model (4-bit) write when something guesses
    the next tokens ahead and the model checks all guesses in one step?
    Which kind of guessing works for which kind of text, and does it still
    help with many users?

WHY
    For one user, each 7B step (~14.5 ms) mostly waits for ~5.5 GB of weights
    to be read; the math units are nearly idle. Checking 4 guessed tokens in
    one step costs about the same as producing 1. Correct guesses = several
    tokens per step. With many users the GPU is already busy with math, so
    the extra checking work may cost more than it saves.

HYPOTHESIS
    one user, REWRITE (answer copies the prompt):  n-gram very good (~2x faster), draft good
    one user, CHAT (new text):                     n-gram little help, draft model moderate (~1.3-1.8x)
    16 users at once:                              gains shrink; may even be slower than no speculation
    Text is IDENTICAL in all three profiles (greedy, temperature 0).

SERVER (run this file once per profile)
    n-gram test on the 7B:
      q7b_awq     7B, no speculation (baseline)          ->  ./deploy/serve.sh q7b_awq
      q7b_ngram   7B + n-gram guesses (4 per step)        ->  ./deploy/serve.sh q7b_ngram
    draft-model test on the 3B:
      q3b_awq     3B, no speculation (baseline)          ->  ./deploy/serve.sh q3b_awq
      q3b_draft   3B + 0.5B draft model (4 per step)      ->  ./deploy/serve.sh q3b_draft

    Why not 0.5B drafting for the 7B: vLLM refused it at startup. A draft must
    have EXACTLY the same vocabulary table as the target. Same tokenizer is not
    enough: the 7B pads its table to 152,064 entries, the 0.5B/3B use 151,936.

WORKLOADS (prompt files built by bench/data/make_e9_data.py, greedy, natural answer length)
    rewrite   "fix the grammar in this text and return it": the answer copies the prompt
    chat      open-ended questions: the answer is new text

RUNS
    rewrite_c1    1 user at a time    10 requests
    chat_c1       1 user at a time    10 requests
    rewrite_c16   16 users at a time  48 requests
    chat_c16      16 users at a time  48 requests

WHAT TO COMPARE
    TPOT p50 (time per token: the main speed number), output tok/s, TTFT
    and, printed by the runner for speculation profiles:
      acceptance rate      share of guessed tokens that were correct
      tokens per step      average tokens produced per model step (1.0 = no gain)

HOW TO RUN (about 2 minutes per profile)
    Terminal 1:  ./deploy/serve.sh q7b_awq      Terminal 2:  python bench/e9_speculative.py
    Terminal 1:  ./deploy/serve.sh q7b_ngram    Terminal 2:  python bench/e9_speculative.py
    Terminal 1:  ./deploy/serve.sh q3b_awq      Terminal 2:  python bench/e9_speculative.py
    Terminal 1:  ./deploy/serve.sh q3b_draft    Terminal 2:  python bench/e9_speculative.py
    Then say "check".

RESULT (2026-12-29), time per token (TPOT p50), lower is better
                     7B        7B+ngram   accepted  tok/step |  3B       3B+draft   accepted  tok/step
    rewrite, 1 user  14.4 ms   5.8 ms     38%       2.52     |  7.8 ms   5.3 ms     89%       4.55
    chat,    1 user  14.4 ms   14.3 ms     2%       1.07     |  7.8 ms   9.4 ms     41%       2.65
    rewrite, 16      21.1 ms   25.9 ms    37%       2.47     | 11.5 ms  12.8 ms     92%       4.67
    chat,    16      17.1 ms   53.6 ms     2%       1.07     |  9.6 ms  19.3 ms     44%       2.77

    * Best case: n-gram on copy-heavy text for ONE user, 2.5x faster, because
      its guesses cost nothing.
    * The 0.5B draft guesses very well (89-92% on rewrites, ~42% on chat) but
      it is only ~2x faster than the 3B, so making 4 guesses costs almost as
      much as the 3B's own steps: 1.5x faster on rewrites, SLOWER on chat.
      A draft must be much cheaper than the target (5-10x or more) to pay off.
    * With 16 users every variant is slower (up to 3x): the GPU has no spare
      capacity left to check guesses.
    * Startup surprise: a 0.5B draft cannot serve the 7B (vocab 151,936 vs
      152,064); draft and target must have identical vocabulary tables.
    * TTFT gets worse with a draft model (the draft must also process the prompt).
    (Each run picked its own random 10/48 prompts, so output totals differ slightly;
     time per token is the fair comparison.)
=============================================================================
"""
from runner import require_server, run

require_server("q7b_awq", "q7b_ngram", "q3b_awq", "q3b_draft")


def prompts(file, max_tokens):
    """A workload from one of the E9 prompt files: greedy, answer stops naturally."""
    return ["--dataset-name", "custom", "--dataset-path", f"bench/data/{file}.jsonl",
            "--custom-output-len", str(max_tokens), "--temperature", "0"]


REWRITE, CHAT = prompts("rewrite", 350), prompts("chat", 250)

run("e9", "rewrite_c1",  ["--max-concurrency", "1",  "--num-prompts", "10"], workload=REWRITE)
run("e9", "chat_c1",     ["--max-concurrency", "1",  "--num-prompts", "10"], workload=CHAT)
run("e9", "rewrite_c16", ["--max-concurrency", "16", "--num-prompts", "48"], workload=REWRITE)
run("e9", "chat_c16",    ["--max-concurrency", "16", "--num-prompts", "48"], workload=CHAT)
