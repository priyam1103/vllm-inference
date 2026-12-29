"""
Build training data for the E13 LoRA adapters, using the base model itself.

Idea ("distilling a system prompt into an adapter"): ask the 0.5B base model each
question WITH a style instruction in the system prompt, and save its answers.
Training an adapter on (question -> styled answer) WITHOUT the instruction
teaches the adapter to answer in that style on its own.

Three styles, so the adapters behave visibly differently:
    pirate   answers like a cheerful pirate
    formal   answers like a very formal butler
    kid      explains as if to a 5-year-old, very short

Needs the 0.5B server running:  ./deploy/serve.sh tuned
Run:  python bench/data/make_e13_data.py      (about 1 minute)
Writes bench/data/lora_<style>.jsonl  (questions not used in training are kept for testing)
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI

HERE = Path(__file__).parent
STYLES = {
    "pirate": "You are a cheerful pirate. Answer every question in pirate speak "
              "(arr, matey, ye, me hearties), but keep the facts correct. Keep it to 2-4 sentences.",
    "formal": "You are an extremely formal and polite English butler. Answer with elaborate courtesy "
              "('Indeed, sir', 'If I may be so bold'), but keep the facts correct. Keep it to 2-4 sentences.",
    "kid":    "Explain everything as if talking to a 5-year-old child: very simple words, "
              "one or two short sentences, and a friendly comparison.",
}
TOPICS = ["the moon", "rain", "volcanoes", "electricity", "the internet", "bees", "airplanes",
          "the ocean", "dinosaurs", "computers", "the sun", "trees", "money", "music", "snow",
          "the heart", "rainbows", "magnets", "trains", "bread", "stars", "earthquakes",
          "batteries", "clouds", "fish"]
TEMPLATES = ["What is {}?", "How does {} work?", "Tell me one interesting fact about {}.",
             "Why is {} important?"]
QUESTIONS = [t.format(topic) for topic in TOPICS for t in TEMPLATES]      # 100 questions

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

def answer(style, q):
    r = client.chat.completions.create(model=MODEL, temperature=0.7, max_tokens=150, messages=[
        {"role": "system", "content": STYLES[style]}, {"role": "user", "content": q}])
    return {"question": q, "answer": r.choices[0].message.content.strip()}

for style in STYLES:
    with ThreadPoolExecutor(16) as pool:                       # 16 requests at a time: batching!
        rows = list(pool.map(lambda q: answer(style, q), QUESTIONS))
    with open(HERE / f"lora_{style}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{style}: {len(rows)} examples, e.g.\n   Q: {rows[0]['question']}\n   A: {rows[0]['answer'][:160]}\n")
