"""
runner.py: shared helper used by every experiment file (e0_..., e1_..., e2_...).

It runs ONE vLLM benchmark against the server that is running right now and
saves the result in bench/ with a self-describing filename:

    <experiment>__<run>__<server profile>__s<seed>.json
    e.g.  e2__poisson40__default__s51234.json

What it takes care of, so experiment files stay short:
  * the common workload: random prompts, 256 tokens in, 128 tokens out (--ignore-eos)
  * a FRESH random seed every run, so no prompt is ever reused from an earlier
    run (otherwise the prefix cache makes later runs look faster than they are)
  * --save-detailed, so every token gap (ITL) is saved for stutter analysis
  * recording the experiment, run name and server profile INSIDE the JSON
    (--metadata), so every result knows which settings produced it
  * sampling the SERVER's own counters 4 times per second during the run:
    requests in the batch (running) and in the queue (waiting), saved to
    bench/<name>.queue.csv, with the peaks printed at the end
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
BENCH = PROJECT / "bench"
VLLM = PROJECT / ".vllm" / "bin" / "vllm"
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SERVER = "http://localhost:8000"

# The standard workload. An experiment can override any of these in its own args
# (when a flag appears twice, the later value wins).
WORKLOAD = ["--dataset-name", "random",
            "--random-input-len", "256",
            "--random-output-len", "128",
            "--ignore-eos"]


def server_profile():
    """Which serve.sh profile is running (written by deploy/serve.sh)."""
    f = BENCH / ".server_profile"
    return f.read_text().strip() if f.exists() else "unknown"


def server_model():
    """Which model the server is running (written by deploy/serve.sh)."""
    f = BENCH / ".server_model"
    return f.read_text().strip() if f.exists() else DEFAULT_MODEL


def require_server(*allowed_profiles):
    """Stop early if the server is down or running a profile this experiment doesn't use."""
    try:
        urllib.request.urlopen(f"{SERVER}/health", timeout=3)
    except OSError:
        sys.exit("server is not running. Start it first, e.g.:  ./deploy/serve.sh default")
    profile = server_profile()
    if allowed_profiles and profile not in allowed_profiles:
        sys.exit(f"server profile is '{profile}', but this experiment needs one of: "
                 f"{', '.join(allowed_profiles)}.  Restart with:  ./deploy/serve.sh {allowed_profiles[0]}")
    return profile


def _sample_queue(stop, rows, t0):
    """Read running/waiting from /metrics every 0.25 s until told to stop."""
    while not stop.is_set():
        try:
            text = urllib.request.urlopen(f"{SERVER}/metrics", timeout=2).read().decode()
            vals = {}
            for line in text.splitlines():
                for key in ("running", "waiting"):
                    if line.startswith(f"vllm:num_requests_{key}{{"):
                        vals[key] = int(float(line.rsplit(" ", 1)[1]))
            rows.append((round(time.time() - t0, 2), vals.get("running", 0), vals.get("waiting", 0)))
        except OSError:
            pass
        stop.wait(0.25)


def _counters():
    """Read vLLM's speculative-decoding counters from /metrics (0 if speculation is off)."""
    names = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
    vals = dict.fromkeys(names, 0.0)
    try:
        text = urllib.request.urlopen(f"{SERVER}/metrics", timeout=3).read().decode()
    except OSError:
        return vals
    for line in text.splitlines():
        for n in names:
            if line.startswith((f"vllm:spec_decode_{n}{{", f"vllm:spec_decode_{n}_total{{")):
                vals[n] += float(line.rsplit(" ", 1)[1])
    return vals


def run(experiment, run_name, args, workload=None):
    """Run one benchmark and return the result name (filename without .json).

    workload: replaces the standard WORKLOAD flags (e.g. a custom prompt file)."""
    profile = server_profile()
    seed = int(time.time()) % 100000
    name = f"{experiment}__{run_name}__{profile}__s{seed}"

    cmd = [str(VLLM), "bench", "serve",
           "--model", server_model(), "--host", "localhost", "--port", "8000",
           *(WORKLOAD if workload is None else workload), *args,
           "--seed", str(seed),
           "--save-detailed", "--save-result",
           "--result-dir", str(BENCH), "--result-filename", f"{name}.json",
           "--metadata", f"experiment={experiment}", f"run={run_name}", f"server_profile={profile}",
           f"server_model={server_model()}"]

    print(f"\n=== {experiment} / {run_name}  (server profile: {profile}, seed {seed}) ===")
    before = _counters()
    stop, rows = threading.Event(), []
    sampler = threading.Thread(target=_sample_queue, args=(stop, rows, time.time()), daemon=True)
    sampler.start()
    try:
        subprocess.run(cmd, check=True, cwd=PROJECT, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    finally:
        stop.set(); sampler.join()

    spec = {k: _counters()[k] - before[k] for k in before}
    if spec["num_draft_tokens"] > 0:
        spec["acceptance_rate"] = spec["num_accepted_tokens"] / spec["num_draft_tokens"]
        spec["tokens_per_step"] = 1 + spec["num_accepted_tokens"] / spec["num_drafts"]
        (BENCH / f"{name}.spec.json").write_text(json.dumps(spec, indent=1))
        print(f"speculation: {spec['acceptance_rate']:.0%} of guesses accepted, "
              f"{spec['tokens_per_step']:.2f} tokens per step  (bench/{name}.spec.json)")

    with open(BENCH / f"{name}.queue.csv", "w") as f:
        f.write("seconds,running,waiting\n")
        f.writelines(f"{t},{r},{w}\n" for t, r, w in rows)
    if rows:
        print(f"server side: peak running {max(r for _, r, _ in rows)}, "
              f"peak waiting {max(w for _, _, w in rows)}  (bench/{name}.queue.csv)")
    print(f"saved bench/{name}.json")
    return name
