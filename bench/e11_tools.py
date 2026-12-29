"""
=============================================================================
EXPERIMENT E11: Tool calling
=============================================================================
Phase       5 (tuning), generation features
Status      DONE (2026-12-29): 0.5B, 3B, 7B

QUESTION
    Given 3 tools, does the model call the RIGHT tool (or correctly none),
    with the RIGHT arguments, and then use the tool's result in its answer?
    How much does model size matter?

HOW IT WORKS
    The app (this script) sends a question + 3 tool descriptions, with
    tool_choice="auto" (the model decides). If the model asks for tools, the
    app runs the (fake) functions, sends the results back, and asks again,
    up to 3 rounds, until the model gives a final text answer.

    get_weather(city)            fake weather for 5 cities
    get_order_status(order_id)   fake orders A1042, B2210, C3307
    calculate(expression)        real arithmetic (safe evaluator)

TEST SET (18 questions, the right action is known for each)
    weather (4, one needs TWO calls) · orders (3) · math (3) ·
    no tool needed (5) · missing information: "What's the weather like?" (1)
    plus 2 that mix a tool with reasoning

WHAT IS MEASURED (per question)
    decision ok    called exactly the expected tools (or none when none is needed)
    args ok        the arguments were right (city, order ID, value of the expression)
    parse failure  the model wrote a tool call the server could not read
    answer ok      the final answer contains the real data (temperature, status, result)
    requests       how many model calls the question needed

SERVER (tool calling is enabled in every profile by deploy/serve.sh)
    tuned (0.5B) · q3b_awq (3B) · q7b_awq (7B)   ->  ./deploy/serve.sh <profile>

HOW TO RUN
    Terminal 2:  python bench/e11_tools.py
    Results saved to bench/e11_tools__<profile>.md

RESULT
    0.5B (2026-12-29): decision 13/18 · args 12/18 · answer 12/18 (13 before a checker fix) ·
    parse failures 0 · 31 model requests for 18 questions
    * Did NOT call when needed, while the info was in the question:
      "umbrella in London" and "order A1042" -> asked the user for the city / order number.
    * Called a tool when NOT needed: "capital of Italy" -> get_weather(Rome).
    * Did half the job: "total for A1042 and where is it" -> calculated, never checked the order;
      "check the real Paris temperature first" -> skipped the check.
    * Bad arguments + retry loop: calculate("15% of 2480") failed 3 times in a row (the round limit stopped it).
    * Ignored the tool result: calculate returned 7006652, the answer said "700,665,200".
      (The first checker version counted this as correct because "7006652" appears inside
      "700665200"; fixed to compare whole numbers.)
    * Confused: "Who wrote Romeo and Juliet?" -> "I would need to use the get_weather tool".
    * The tool-call FORMAT was always right (0 parse failures): the problems are judgment, not syntax.

    3B (2026-12-29): decision 16/18 · args 16/18 · answer 17/18 · parse failures 1 · 32 requests
    * Fixed every 0.5B mistake: found London and A1042 in the question, did both parts
      of the two-part questions, wrote a valid expression for "15% of 2480", reported
      the tool's results exactly, called nothing for the capital of Italy.
    * "Check the real temperature first" -> get_weather(Paris) THEN calculate(8*9/5+32):
      a sensible extra call; scored as a miss only because the checker expected weather alone.
    * One real failure: "Who wrote Romeo and Juliet?" -> called get_movie_writer(...), a tool
      that DOES NOT EXIST (invented), then wrote a raw <tool_call> as text (1 parse failure).
      Apps must reject calls to unknown tools.

    7B (2026-12-29): decision 17/18 · args 17/18 · answer 16/18 · parse failures 0 · 32 requests
    * No invented tools, no format errors, answered Romeo and Juliet directly.
    * The Fahrenheit question: same sensible extra calculate() as the 3B (checker strictness).
    * C3307: said "being processed" instead of "processing" (checker strictness; the answer is right).
    * One real miss: the two-part order question. It called BOTH tools, but one per round
      (3 requests, 3.5 s instead of ~0.8 s), and its final answer left out the total ($64.85).
    * Every question took about 2x longer than with the 3B (the 7B is slower per token).

    SUMMARY (scores adjusted for the checker-strictness cases)
                         0.5B     3B           7B
      really correct     12/18    17/18        17/18
      typical failure    judgment (missed info, wrong/half calls, retry loop)
                                  invented a tool   left out part of the answer
      speed per question  fast    ~0.5 s       ~0.9 s
    * The jump that matters is 0.5B -> 3B. On this test the 7B is not better than the 3B,
      just different in how it fails, and twice as slow.
=============================================================================
"""
import ast
import json
import operator
import re
import time
from openai import OpenAI
from runner import BENCH, require_server, server_model

# ---------- the tools, as the model sees them ----------
def tool(name, description, prop, prop_desc):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {prop: {"type": "string", "description": prop_desc}},
                       "required": [prop]}}}

TOOLS = [
    tool("get_weather", "Get the current weather for a city.", "city", "City name, e.g. Tokyo"),
    tool("get_order_status", "Look up the shipping status of a customer order.", "order_id", "Order ID, e.g. A1042"),
    tool("calculate", "Evaluate an arithmetic expression exactly.", "expression", "e.g. (2 + 3) * 4"),
]

# ---------- what the tools actually do (fake data) ----------
WEATHER = {"tokyo": (9, "cloudy"), "london": (6, "rain"), "paris": (8, "sunny"),
           "berlin": (3, "snow"), "mumbai": (31, "humid")}
ORDERS = {"A1042": {"status": "shipped", "eta": "2026-12-31"},
          "B2210": {"status": "delivered", "delivered_on": "2026-12-27"},
          "C3307": {"status": "processing", "eta": "2027-01-05"}}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}

def calc(expr):
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.operand))
        raise ValueError("not arithmetic")
    return ev(ast.parse(expr.replace(",", "").replace("%", "/100"), mode="eval").body)

def run_tool(name, args):
    try:
        if name == "get_weather":
            t, c = WEATHER[args["city"].strip().lower()]
            return {"city": args["city"], "temperature_c": t, "condition": c}
        if name == "get_order_status":
            return {"order_id": args["order_id"], **ORDERS[args["order_id"].strip().upper()]}
        if name == "calculate":
            v = calc(args["expression"])
            return {"result": round(v, 4)}
    except Exception as e:                      # unknown city / order / bad expression
        return {"error": f"{type(e).__name__}: {e}"}
    return {"error": f"unknown tool {name}"}

# ---------- the test set: (question, expected calls, facts the final answer must contain) ----------
W, O, C = "get_weather", "get_order_status", "calculate"
CASES = [
    ("What's the weather in Tokyo right now?",                 [(W, "tokyo")],                ["9"]),
    ("Should I take an umbrella in London today?",             [(W, "london")],               ["rain"]),
    ("Is it warmer in Paris or Berlin today?",                 [(W, "paris"), (W, "berlin")], ["paris"]),
    ("How hot is it in Mumbai?",                               [(W, "mumbai")],               ["31"]),
    ("Where is my order A1042?",                               [(O, "A1042")],                ["shipped"]),
    ("Has order B2210 been delivered yet?",                    [(O, "B2210")],                ["delivered"]),
    ("Can you check the status of order C3307?",               [(O, "C3307")],                ["processing"]),
    ("What is 1234 * 5678?",                                   [(C, 7006652)],                ["7006652"]),
    ("What is 15% of 2480?",                                   [(C, 372)],                    ["372"]),
    ("What is (17.5 + 4.25) * 12?",                            [(C, 261)],                    ["261"]),
    ("What is the capital of Italy?",                          [],                            ["rome"]),
    ("Write a haiku about winter.",                            [],                            []),
    ("Hi! How are you today?",                                 [],                            []),
    ("What does HTTP stand for?",                              [],                            ["hypertext"]),
    ("Who wrote Romeo and Juliet?",                            [],                            ["shakespeare"]),
    ("What's the weather like?",                               [],                            []),   # no city: should ask
    ("My order A1042 cost 59.90 and shipping 4.95. What did I pay in total, and where is it?",
                                                               [(C, 64.85), (O, "A1042")],    ["64.85", "shipped"]),
    ("If it's 8 degrees in Paris, how many degrees is that in Fahrenheit? Check the real temperature first.",
                                                               [(W, "paris")],                ["46"]),
]

def args_match(name, args, expected):
    try:
        if name == W: return args["city"].strip().lower() == expected
        if name == O: return args["order_id"].strip().upper() == expected
        if name == C: return abs(calc(args["expression"]) - expected) < 0.01
    except Exception:
        return False

# ---------- run ----------
profile = require_server("tuned", "q3b_awq", "q7b_awq")
model = server_model()
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
SYSTEM = "You are a helpful assistant. Use the tools when they are needed to answer; otherwise answer directly."

rows, totals = [], dict(decision=0, args=0, parse_fail=0, answer=0, requests=0)
for question, expected, facts in CASES:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    calls, parse_fail, requests, t0 = [], False, 0, time.perf_counter()
    for _ in range(3):                                         # at most 3 rounds of tool use
        r = client.chat.completions.create(model=model, messages=messages, tools=TOOLS, tool_choice="auto",
                                           temperature=0, max_tokens=300)
        requests += 1
        msg = r.choices[0].message
        if not msg.tool_calls:
            parse_fail |= "<tool_call>" in (msg.content or "")
            break
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in msg.tool_calls]})
        for c in msg.tool_calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except ValueError:
                args = {}
            calls.append((c.function.name, args))
            messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(run_tool(c.function.name, args))})
    answer = (msg.content or "").strip()
    ms = (time.perf_counter() - t0) * 1000

    decision_ok = sorted({n for n, _ in calls}) == sorted({n for n, _ in expected})
    args_ok = decision_ok and all(any(n == en and args_match(n, a, ev) for n, a in calls) for en, ev in expected)
    norm = answer.lower().replace(",", "")
    # numbers must match as whole numbers: "7006652" must not count inside "700665200"
    answer_ok = all(re.search(rf"(?<![\d.]){re.escape(f)}(?!\d)", norm) if f[0].isdigit() else f in norm
                    for f in facts)
    for k, v in [("decision", decision_ok), ("args", args_ok), ("parse_fail", parse_fail),
                 ("answer", answer_ok), ("requests", requests)]:
        totals[k] += v
    called = ", ".join(f"{n}({json.dumps(a)})" for n, a in calls) or "-"
    mark = lambda b: "✅" if b else "❌"
    print(f"{mark(decision_ok)}{mark(args_ok)}{mark(answer_ok)} {question[:55]:<55} → {called[:70]}")
    rows.append(f"| {question} | {called} | {mark(decision_ok)} | {mark(args_ok)} | {mark(answer_ok)} | "
                f"{requests} | {ms:.0f} | {answer[:120].replace('|', '/').replace(chr(10), ' ')} |")

n = len(CASES)
summary = (f"decision ok {totals['decision']}/{n} · args ok {totals['args']}/{n} · answer ok {totals['answer']}/{n} · "
           f"parse failures {totals['parse_fail']} · model requests {totals['requests']} for {n} questions")
print(f"\n{model}: {summary}")
out = BENCH / f"e11_tools__{profile}.md"
out.write_text(f"# E11 tool calling: profile `{profile}`, model `{model}`\n\n{summary}\n\n"
               "| question | tools called | decision | args | answer | requests | ms | final answer |\n"
               "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
print(f"saved {out.relative_to(BENCH.parent)}")
