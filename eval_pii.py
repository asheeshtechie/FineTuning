"""
eval_on_val.py
--------------
Evaluate the fine-tuned Granite PII adapter on the held-out validation set.

For each example in val.jsonl it runs the model's redaction on the user input
and compares it to the ground-truth assistant output. Reports:
  - exact-match accuracy (strict: prediction == ground truth)
  - tag recall   (did it catch every placeholder the truth has? -> misses)
  - tag spurious (did it add placeholders the truth doesn't have? -> over-redaction)
  - a printout of every mismatch, for error analysis (Lever 7)

Run:
    python eval_on_val.py
"""

import json
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE = "ibm-granite/granite-3.3-2b-instruct"
ADAPTER = "granite-pii-lora/checkpoint-135"   # <-- set to YOUR checkpoint folder
VAL_FILE = "val.jsonl"
LIMIT = None          # set to an int (e.g. 50) to eval only the first N for speed
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

SYSTEM = ("You are a PII redaction tool. Replace personal information with typed "
          "placeholders like [NAME], [PHONE], [EMAIL], [ADDRESS], [SSN], "
          "[CREDIT_CARD], [DOB], [IP]. Leave all other text unchanged.")

TAG_RE = re.compile(r"\[[A-Z_]+\]")   # matches placeholders like [NAME], [SSN]

# ---------------------------------------------------------------------------
# Load model + adapter
# ---------------------------------------------------------------------------
print(f"Loading on {DEVICE} ...")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).to(DEVICE)
model = PeftModel.from_pretrained(model, ADAPTER).to(DEVICE)
model.eval()
print("Ready.\n")


def redact(text: str) -> str:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": text}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True,
        return_tensors="pt", return_dict=True).to(DEVICE)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True,
                            clean_up_tokenization_spaces=False).strip()


# ---------------------------------------------------------------------------
# Load val set: each row is {"messages": [system, user, assistant]}
# ---------------------------------------------------------------------------
rows = []
with open(VAL_FILE) as f:
    for line in f:
        msgs = json.loads(line)["messages"]
        user = next(m["content"] for m in msgs if m["role"] == "user")
        gold = next(m["content"] for m in msgs if m["role"] == "assistant")
        rows.append((user, gold))
if LIMIT:
    rows = rows[:LIMIT]

# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------
exact = 0
missed_tags = 0          # truth had a tag the prediction lacked
spurious_tags = 0        # prediction had a tag the truth lacked
mismatches = []

for i, (user, gold) in enumerate(rows, 1):
    pred = redact(user)
    if pred == gold:
        exact += 1
    else:
        mismatches.append((user, gold, pred))

    gold_tags = TAG_RE.findall(gold)
    pred_tags = TAG_RE.findall(pred)
    # multiset-style difference
    g, p = gold_tags.copy(), pred_tags.copy()
    for t in list(g):
        if t in p:
            p.remove(t); g.remove(t)
    missed_tags += len(g)       # leftover truth tags = misses (dangerous!)
    spurious_tags += len(p)     # leftover pred tags = over-redaction

    if i % 20 == 0:
        print(f"  ...{i}/{len(rows)}")

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
n = len(rows)
print("\n" + "=" * 70)
print("VALIDATION RESULTS")
print("=" * 70)
print(f"Examples evaluated : {n}")
print(f"Exact match        : {exact}/{n}  ({exact/n:.1%})")
print(f"Missed PII tags    : {missed_tags}   (truth had a tag the model didn't emit)")
print(f"Spurious PII tags  : {spurious_tags}   (model over-redacted)")

if mismatches:
    print("\n" + "=" * 70)
    print(f"MISMATCHES ({len(mismatches)}) — for error analysis")
    print("=" * 70)
    for user, gold, pred in mismatches:
        print(f"IN  : {user}")
        print(f"GOLD: {gold}")
        print(f"PRED: {pred}\n")
else:
    print("\nNo mismatches — perfect exact match on the validation set.")