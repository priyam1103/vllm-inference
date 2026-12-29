import time
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

start = time.perf_counter()
stream = client.chat.completions.create(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    messages=[{"role": "user", "content": "Explain how a bicycle works in about 150 words."}],
    max_tokens=200, temperature=0, stream=True,
)

arrivals, text = [], ""
for chunk in stream:
    piece = chunk.choices[0].delta.content if chunk.choices else None
    if piece:                                   # skip the opening chunk (no text) and the end
        arrivals.append(time.perf_counter())    # timestamp every token as it arrives
        text += piece

ttft  = (arrivals[0] - start) * 1000
itl   = (arrivals[-1] - arrivals[0]) / (len(arrivals) - 1) * 1000
total = (arrivals[-1] - start) * 1000
print(text, "\n")
print(f"tokens: {len(arrivals)} | TTFT: {ttft:.1f} ms | ITL: {itl:.2f} ms ({1000/itl:.0f} tok/s) | total: {total:.0f} ms")