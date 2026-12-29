"""
Build the two prompt sets used by experiment E9 (speculative decoding).

  rewrite.jsonl  COPY-HEAVY: "fix the grammar in this text and return it".
                 The answer repeats most of the prompt, so guesses copied from
                 the prompt (n-gram speculation) should be right very often.
  chat.jsonl     OPEN-ENDED: questions whose answers are new text.
                 Nothing to copy, so n-gram guesses rarely help; a draft model
                 has to actually predict the words.

Run once:  python bench/data/make_e9_data.py
"""
import itertools
import json
from pathlib import Path

HERE = Path(__file__).parent

# Paragraphs with deliberate grammar and spelling mistakes.
PARAGRAPHS = [
    "The Eiffel Tower is a wrought-iron lattice tower in Paris. It were designed by the company of "
    "Gustave Eiffel and build between 1887 and 1889. At first many artist criticised it's design, but "
    "today it is one of the most visited monument in the world.",
    "Photosynthesis is the proces plants use to turn light into energy. The leafs absorb sunlight and "
    "carbon dioxide, and they releases oxygen as a by-product. Without this process, most life on "
    "earth would not exists.",
    "A bicycle chain transfer the force from the pedals to the rear wheel. When the rider push the "
    "pedals, the chain turn the rear sprocket, and the wheel pushes against the road. This is why the "
    "bike move forward.",
    "The internet is a global network of computer that communicate using shared rules called "
    "protocols. Data is splitted into small packets, which travels separately and are put back "
    "together at there destination.",
    "Coffee was first discovered in Ethiopia, according to legend, by a goat herder who noticed his "
    "goats was very energetic after eating certain berrys. Today coffee is one of the most popular "
    "drink in the world.",
    "The human heart pump blood through the body about seventy time per minute. It have four chambers, "
    "two atrium and two ventricles, which works together to keep blood flowing in one direction.",
    "Mount Everest is the highest mountain on earth, with a height of around 8,849 metres. Climbers "
    "usually needs several weeks to adapt to the thin air before they tries to reach the summit.",
    "Electric cars uses large batteries instead of fuel tanks. They produces no exhaust while driving, "
    "but there total impact on the environment depend on how the electricity is generated.",
]

QUESTIONS = [
    "Explain how a refrigerator keeps food cold, in one paragraph.",
    "What are three benefits of regular exercise? Explain each briefly.",
    "Write a short story (about 120 words) about a robot that learns to paint.",
    "Why is the sky blue? Explain it to a 12-year-old.",
    "Give five tips for learning a new language, with one sentence each.",
    "Describe the water cycle in a few sentences.",
    "What is the difference between a virus and a bacterium?",
    "Write a polite email asking a colleague to move a meeting to Friday.",
    "Explain what a database index is and why it makes queries faster.",
    "Suggest a three-day itinerary for a first visit to Rome.",
    "How do vaccines help the immune system? Keep it simple.",
    "Compare trains and planes for a 500 km trip: pros and cons.",
    "Explain recursion in programming with a simple example.",
    "What should someone consider before adopting a dog?",
    "Write a short motivational paragraph for someone starting a new job.",
    "Explain how compound interest works with a small example.",
]

with open(HERE / "rewrite.jsonl", "w") as f:
    for a, b in itertools.permutations(range(len(PARAGRAPHS)), 2):     # 56 different two-paragraph texts
        text = PARAGRAPHS[a] + "\n\n" + PARAGRAPHS[b]
        prompt = ("Fix the grammar and spelling mistakes in the following text. "
                  "Return only the corrected text, nothing else.\n\n" + text)
        f.write(json.dumps({"prompt": prompt}) + "\n")

with open(HERE / "chat.jsonl", "w") as f:
    for q in QUESTIONS * 4:                                              # 64 lines (repeats are fine:
        f.write(json.dumps({"prompt": q}) + "\n")                       #  prompts are short)

print("wrote", HERE / "rewrite.jsonl", "and", HERE / "chat.jsonl")
