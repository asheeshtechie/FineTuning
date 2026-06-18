"""
generate_pii_dataset.py
-----------------------
Generates a synthetic PII-redaction dataset for fine-tuning Granite.

Each example is an (input, output) pair where the output is the input with
PII replaced by typed placeholders. Output is wrapped into the system/user/
assistant chat format and saved as train.jsonl / val.jsonl, ready to load
in the Part 4 training script (locally or on Colab).

Run:
    pip install faker datasets
    python generate_pii_dataset.py
"""

import json
import random
import string

from faker import Faker
from datasets import Dataset

fake = Faker()
random.seed(42)
Faker.seed(42)

# ---------------------------------------------------------------------------
# 1. The placeholder convention  (KEEP THIS CONSISTENT — it's the output vocab)
# ---------------------------------------------------------------------------
#   [NAME] [EMAIL] [PHONE] [ADDRESS] [SSN] [CREDIT_CARD] [DOB] [IP]


def varied_phone() -> str:
    """Produce phone numbers in several formats so the model generalizes."""
    a, b, c = random.randint(200, 999), random.randint(200, 999), random.randint(1000, 9999)
    return random.choice([
        f"{a}-{b}-{c}",
        f"({a}) {b}-{c}",
        f"+1 {a} {b} {c}",
        f"{a}.{b}.{c}",
        f"{a}{b}{c}",
    ])


# slot name  ->  (function that makes a fake value, the placeholder tag)
GENERATORS = {
    "name":        (fake.name,                                              "[NAME]"),
    "email":       (fake.email,                                             "[EMAIL]"),
    "phone":       (varied_phone,                                           "[PHONE]"),
    "address":     (lambda: fake.address().replace("\n", ", "),            "[ADDRESS]"),
    "ssn":         (fake.ssn,                                               "[SSN]"),
    "credit_card": (lambda: fake.credit_card_number(),                      "[CREDIT_CARD]"),
    "dob":         (lambda: fake.date_of_birth().strftime("%m/%d/%Y"),     "[DOB]"),
    "ip":          (fake.ipv4,                                              "[IP]"),
}

# ---------------------------------------------------------------------------
# 2. Templates — varied PII types AND varied surrounding contexts
#    Slot names MUST exist in GENERATORS above; the slot name picks the type.
# ---------------------------------------------------------------------------
TEMPLATES = [
    # casual / chat
    "Hi, I'm {name}, reach me at {phone} or {email}.",
    "Hey it's {name} — my new number is {phone}.",
    "You can email me at {email} anytime.",
    # support tickets / forms
    "Ticket from {name}: card {credit_card} was declined.",
    "Customer {name} (DOB {dob}) requested a refund to {email}.",
    "Please update the shipping address to {address}.",
    "Account holder: {name}, SSN {ssn}, phone {phone}.",
    # logs / technical
    "User {name} logged in from {ip} at 14:32.",
    "Failed login for {email} from IP {ip}.",
    # multi-PII / denser
    "Contact {name} at {email}; backup line {phone}; billing to {address}.",
    "Applicant {name}, SSN {ssn}, DOB {dob}, email {email}.",
    # name as part of a sentence (harder)
    "Please ask {name} to review the document before Friday.",
    "The invoice was sent to {email} and copied to {name}.",
]

# ---------------------------------------------------------------------------
# 3. Negative templates — NO PII. Output == input. Teaches restraint.
#    Include tricky look-alikes (times, room numbers, version numbers).
# ---------------------------------------------------------------------------
NEGATIVE_TEMPLATES = [
    "The meeting is at 3pm in conference room B.",
    "Please review the attached quarterly report.",
    "The server restarted successfully at midnight.",
    "We shipped version 2.4.1 to production today.",
    "Order #4521 has been marked as complete.",
    "The temperature reached 72 degrees this afternoon.",
    "Let's schedule the sync for next Tuesday.",
    "Build passed all 318 unit tests.",
    "The package weighs 4.2 kg and ships tomorrow.",
    "Chapter 7 covers the basics of indexing.",
]

NEGATIVE_RATIO = 0.25  # ~25% of examples have no PII


def generate_example() -> dict:
    """Return {'input': ..., 'output': ...} — perfectly aligned via shared template."""
    if random.random() < NEGATIVE_RATIO:
        text = random.choice(NEGATIVE_TEMPLATES)
        return {"input": text, "output": text}  # unchanged

    template = random.choice(TEMPLATES)
    slot_names = [f for _, f, _, _ in string.Formatter().parse(template) if f]

    fills_in, fills_out = {}, {}
    for slot in slot_names:
        make_value, tag = GENERATORS[slot]   # slot NAME decides the type
        fills_in[slot] = make_value()
        fills_out[slot] = tag

    return {"input": template.format(**fills_in),
            "output": template.format(**fills_out)}


# ---------------------------------------------------------------------------
# 4. Wrap each pair into the chat format (assistant turn = training target)
# ---------------------------------------------------------------------------
SYSTEM = ("You are a PII redaction tool. Replace personal information with typed "
          "placeholders like [NAME], [PHONE], [EMAIL], [ADDRESS], [SSN], "
          "[CREDIT_CARD], [DOB], [IP]. Leave all other text unchanged.")


def to_messages(example: dict) -> dict:
    return {"messages": [
        {"role": "system",    "content": SYSTEM},
        {"role": "user",      "content": example["input"]},
        {"role": "assistant", "content": example["output"]},
    ]}


# ---------------------------------------------------------------------------
# 5. Build, split, save
# ---------------------------------------------------------------------------
def main(n_examples: int = 1200):
    data = [generate_example() for _ in range(n_examples)]

    ds = Dataset.from_list(data)
    ds = ds.map(to_messages, remove_columns=["input", "output"])
    split = ds.train_test_split(test_size=0.1, seed=42)  # 90% train / 10% val

    # Save as JSONL — easy to upload to Colab and load with load_dataset("json", ...)
    for name, subset in [("train", split["train"]), ("val", split["test"])]:
        path = f"{name}.jsonl"
        with open(path, "w") as f:
            for row in subset:
                f.write(json.dumps(row) + "\n")
        print(f"Wrote {len(subset):>4} examples -> {path}")

    # Sanity check: print a couple of samples
    print("\n--- sample (PII) ---")
    print(json.dumps(split["train"][0]["messages"], indent=2))
    print("\n--- counts ---")
    n_neg = sum(1 for r in data if r["input"] == r["output"])
    print(f"total={len(data)}  no-PII negatives={n_neg} ({n_neg/len(data):.0%})")


if __name__ == "__main__":
    main()