import json, glob
import matplotlib.pyplot as plt

# load every saved run, sorted by number of users
runs  = sorted((json.load(open(f)) for f in glob.glob("bench/c*.json")), key=lambda r: r["max_concurrency"])
users = [r["max_concurrency"] for r in runs]

fig, ax = plt.subplots(1, 3, figsize=(15, 4))

ax[0].plot(users, [r["output_throughput"] for r in runs], "o-")
ax[0].set_title("Total output throughput (tok/s)")

ax[1].plot(users, [r["median_ttft_ms"] for r in runs], "o-", label="median")
ax[1].plot(users, [r["p99_ttft_ms"] for r in runs], "o-", label="p99")
ax[1].set_title("Time to first token (ms)"); ax[1].legend()

ax[2].plot(users, [1000 / r["median_tpot_ms"] for r in runs], "o-")
ax[2].set_title("Speed per user (tok/s)")

for a in ax:
    a.set_xscale("log", base=2); a.set_xticks(users, users)   # 1, 8, 32, 128 evenly spaced
    a.set_xlabel("concurrent users"); a.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("results/phase4_load_test.png", dpi=120)
print("saved results/phase4_load_test.png")