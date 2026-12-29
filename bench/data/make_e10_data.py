"""
Build the test sets for experiment E10 (structured output). Every item has the
correct answer stored next to it, so the script can check correctness.

  extract.jsonl   short messages containing a name, a date and an amount,
                  written in different styles. Task: return them as JSON.
  reviews.jsonl   short product reviews labelled positive / negative / neutral.

Run once:  python bench/data/make_e10_data.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent

# (name, ISO date, amount, how the date is written, how the amount is written)
VALUES = [
    ("Maria Lopez",   "2026-03-03", 1250.50, "March 3rd, 2026",   "$1,250.50"),
    ("Tom Becker",    "2026-01-15", 89.00,   "15 January 2026",   "89 dollars"),
    ("Aiko Tanaka",   "2026-07-09", 3400.00, "2026-07-09",        "USD 3,400"),
    ("Samuel Okafor", "2026-11-21", 15.75,   "Nov 21, 2026",      "$15.75"),
    ("Lena Fischer",  "2026-05-02", 999.99,  "the 2nd of May 2026", "999.99 USD"),
    ("Rahul Mehta",   "2026-09-30", 42.00,   "30/09/2026",        "$42"),
    ("Chloe Martin",  "2026-02-14", 610.25,  "February 14, 2026", "six hundred ten dollars and 25 cents ($610.25)"),
    ("Ivan Petrov",   "2026-12-01", 7200.00, "1 Dec 2026",        "$7,200.00"),
    ("Grace Kim",     "2026-04-18", 3.50,    "April 18th 2026",   "$3.50"),
    ("Omar Haddad",   "2026-08-08", 275.40,  "8 August 2026",     "275.40 dollars"),
]

TEMPLATES = [
    "Hi, this is {name}. I paid {amount} on {date} for the annual plan but I still can't log in. Please help!",
    "Invoice note: customer {name} was charged {amount}. Payment date: {date}.",
    "Hello support team, on {date} I ({name}) made a transfer of {amount}. Can you confirm you received it?",
]

with open(HERE / "extract.jsonl", "w") as f:
    for i, (name, iso, amount, date_text, amount_text) in enumerate(VALUES):
        for t in TEMPLATES:
            message = t.format(name=name, amount=amount_text, date=date_text)
            f.write(json.dumps({"message": message, "name": name, "date": iso, "amount": amount,
                                "prompt": "Extract the customer's name, the payment date (YYYY-MM-DD) and "
                                          "the amount (a number) from this message as JSON with keys "
                                          f'"name", "date", "amount".\n\nMessage: {message}'}) + "\n")

REVIEWS = [
    ("Absolutely love it, works perfectly and arrived early.", "positive"),
    ("Best purchase I've made this year. Highly recommend!", "positive"),
    ("Great quality for the price, my kids use it every day.", "positive"),
    ("Exceeded my expectations, the battery lasts forever.", "positive"),
    ("Fantastic customer service and a solid product.", "positive"),
    ("Looks beautiful and was very easy to set up.", "positive"),
    ("Five stars, would buy again without thinking.", "positive"),
    ("Super comfortable, I wear them all the time.", "positive"),
    ("Broke after two days. Complete waste of money.", "negative"),
    ("Terrible. It arrived scratched and the seller ignored me.", "negative"),
    ("Stopped charging after a week, very disappointed.", "negative"),
    ("The smell is awful and it feels cheap.", "negative"),
    ("Do not buy this. It never worked properly.", "negative"),
    ("Way too small and the colour is nothing like the photo.", "negative"),
    ("Returned it immediately, the instructions were useless.", "negative"),
    ("Worst headphones I have ever owned.", "negative"),
    ("It arrived on Tuesday. It is blue.", "neutral"),
    ("Does what it says, nothing more, nothing less.", "neutral"),
    ("Average product. Fine for occasional use.", "neutral"),
    ("The box contained the device and a cable.", "neutral"),
    ("It's okay. Some things are good, some are not.", "neutral"),
    ("I haven't used it enough yet to have an opinion.", "neutral"),
    ("Same as the previous model as far as I can tell.", "neutral"),
    ("Delivery took about a week, which is normal.", "neutral"),
]

with open(HERE / "reviews.jsonl", "w") as f:
    for text, label in REVIEWS:
        f.write(json.dumps({"review": text, "label": label}) + "\n")

print("wrote", HERE / "extract.jsonl", f"({len(VALUES) * len(TEMPLATES)} items) and",
      HERE / "reviews.jsonl", f"({len(REVIEWS)} items)")
