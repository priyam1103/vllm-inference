"""
gateway/app.py: the front door in front of vLLM (phase 6c).

Users talk to the GATEWAY (port 9000). Only the gateway talks to vLLM.
For every request it:
  1. checks the API key        (Authorization: Bearer <key>)          -> 401 if missing/unknown
  2. applies a rate limit       (N requests per minute, per key)       -> 429 if exceeded
  3. caps max_tokens            (no one can ask for a huge answer)
  4. forwards to vLLM           (streaming or not) and returns the answer
  5. records usage per key      (requests, tokens in/out, latency) -> GET /metrics

Configuration comes from environment variables (never hard-coded keys):
  UPSTREAM          where vLLM is, e.g. http://vllm:8000
  GATEWAY_KEYS      "name:key,name:key"   (kept in gateway/.env, not in code)
  RATE_PER_MINUTE   requests per minute per key (default 30)
  MAX_TOKENS_CAP    largest max_tokens allowed  (default 512)
"""
import json
import os
import time
from collections import defaultdict, deque

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

UPSTREAM = os.environ.get("UPSTREAM", "http://localhost:8000")
KEYS = {key: name for name, key in (item.split(":", 1) for item in os.environ.get("GATEWAY_KEYS", "").split(",") if ":" in item)}
RATE_PER_MINUTE = int(os.environ.get("RATE_PER_MINUTE", "30"))
MAX_TOKENS_CAP = int(os.environ.get("MAX_TOKENS_CAP", "512"))

app = FastAPI(title="LLM gateway")
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(300.0))

# ---------- usage metrics (Prometheus format) ----------
REQUESTS = Counter("gateway_requests_total", "Requests by user and outcome", ["user", "status"])
TOKENS = Counter("gateway_tokens_total", "Tokens by user and direction", ["user", "kind"])
LATENCY = Histogram("gateway_request_seconds", "Total time per request, seen by the gateway", ["user"],
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60))

# ---------- 1. API key ----------
def authenticate(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    key = auth[7:] if auth.lower().startswith("bearer ") else ""
    user = KEYS.get(key)
    if user is None:
        REQUESTS.labels("unknown", "401").inc()
        raise HTTPException(401, "missing or invalid API key")
    return user

# ---------- 2. rate limit: sliding window of the last 60 seconds, per user ----------
recent = defaultdict(deque)

def check_rate(user: str):
    now, window = time.time(), recent[user]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= RATE_PER_MINUTE:
        REQUESTS.labels(user, "429").inc()
        raise HTTPException(429, f"rate limit: {RATE_PER_MINUTE} requests per minute",
                            headers={"Retry-After": str(int(60 - (now - window[0])) + 1)})
    window.append(now)

# ---------- 3 + 4 + 5. forward the request ----------
async def forward(request: Request, path: str):
    user = authenticate(request)
    check_rate(user)
    body = await request.json()
    body["max_tokens"] = min(body.get("max_tokens") or MAX_TOKENS_CAP, MAX_TOKENS_CAP)   # 3. cap the answer length
    if body.get("max_completion_tokens"):
        body["max_completion_tokens"] = min(body["max_completion_tokens"], MAX_TOKENS_CAP)
    t0 = time.perf_counter()

    if not body.get("stream"):                                     # 4a. normal request
        r = await client.post(path, json=body)
        is_json = r.headers.get("content-type", "").startswith("application/json")
        usage = (r.json().get("usage") or {}) if is_json else {}
        record(user, r.status_code, usage, t0)
        return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))

    body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}   # ask vLLM for token counts

    async def stream():                                            # 4b. streaming: pass each chunk through
        usage, status = {}, 200
        async with client.stream("POST", path, json=body) as r:
            status = r.status_code
            async for line in r.aiter_lines():
                if line.startswith("data: {"):
                    usage = json.loads(line[6:]).get("usage") or usage
                yield line + "\n"
        record(user, status, usage, t0)

    return StreamingResponse(stream(), media_type="text/event-stream")

def record(user, status, usage, t0):                               # 5. usage per user
    REQUESTS.labels(user, str(status)).inc()
    TOKENS.labels(user, "prompt").inc(usage.get("prompt_tokens", 0))
    TOKENS.labels(user, "completion").inc(usage.get("completion_tokens", 0))
    LATENCY.labels(user).observe(time.perf_counter() - t0)

# ---------- routes ----------
@app.post("/v1/chat/completions")
async def chat(request: Request):
    return await forward(request, "/v1/chat/completions")

@app.post("/v1/completions")
async def completions(request: Request):
    return await forward(request, "/v1/completions")

@app.get("/v1/models")
async def models(request: Request):
    authenticate(request)
    r = await client.get("/v1/models")
    return Response(r.content, status_code=r.status_code, media_type="application/json")

@app.get("/health")                       # no key needed: used by Docker / load balancers
async def health():
    try:
        ok = (await client.get("/health", timeout=3)).status_code == 200
    except httpx.HTTPError:
        ok = False
    return JSONResponse({"gateway": "ok", "vllm": "ok" if ok else "down"}, status_code=200 if ok else 503)

@app.get("/metrics")                      # usage numbers, for Prometheus
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
