"""
use_pii_guardrail.py
--------------------
Load the fine-tuned Granite PII adapter and run it as a redaction guardrail.

Combines:
  1. Loading the base model + your trained LoRA adapter
  2. redact()                 -> plain redaction
  3. redact_with_confidence() -> redaction + a "needs human review" flag
  4. regex_backstop()         -> guarantees rigidly-formatted PII is caught
  5. guardrail()              -> model + regex hybrid (the production path)

Prereqs:
    pip install torch transformers peft        # already installed from training
    # You must have a trained adapter on disk (from train_pii_lora_local.py).

Run:
    python use_pii_guardrail.py

EDIT THIS if your checkpoint folder differs:
    ADAPTER = "granite-pii-lora/checkpoint-135"
"""

import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE = "ibm-granite/granite-3.3-2b-instruct"
ADAPTER = "granite-pii-lora/checkpoint-135"   # <-- your saved checkpoint folder
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# MUST match the system prompt used during training
SYSTEM = ("You are a PII redaction tool. Replace personal information with typed "
          "placeholders like [NAME], [PHONE], [EMAIL], [ADDRESS], [SSN], "
          "[CREDIT_CARD], [DOB], [IP]. Leave all other text unchanged.")

# ---------------------------------------------------------------------------
# Load base model, then snap the LoRA adapter on top
# ---------------------------------------------------------------------------
print(f"Loading on {DEVICE} ...")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER)          # tokenizer saved with adapter
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).to(DEVICE)
model = PeftModel.from_pretrained(model, ADAPTER).to(DEVICE)
model.eval()
print("Ready.\n")


def _build_inputs(text: str):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": text}]
    # transformers 5.x: return a dict (input_ids + attention_mask), unpack with **
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True,
        return_tensors="pt", return_dict=True).to(DEVICE)


# ---------------------------------------------------------------------------
# 1. Plain redaction (greedy = deterministic)
# ---------------------------------------------------------------------------
def redact(text: str) -> str:
    inputs = _build_inputs(text)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# 2. Redaction + confidence (flag low-certainty outputs for human review)
# ---------------------------------------------------------------------------
def redact_with_confidence(text: str, threshold: float = 0.90) -> dict:
    inputs = _build_inputs(text)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                             return_dict_in_generate=True, output_scores=True)
    gen = out.sequences[0][prompt_len:]
    scores = model.compute_transition_scores(
        out.sequences, out.scores, normalize_logits=True)[0]
    min_conf = scores.exp().min().item()       # least-confident generated token
    return {
        "redacted": tokenizer.decode(gen, skip_special_tokens=True),
        "min_confidence": round(min_conf, 3),
        "needs_review": min_conf < threshold,
    }


# ---------------------------------------------------------------------------
# 3. Regex backstop — guarantees rigidly-formatted PII is caught
# ---------------------------------------------------------------------------
PATTERNS = {
    "[EMAIL]":       r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    "[SSN]":         r"\b\d{3}-\d{2}-\d{4}\b",
    "[IP]":          r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "[CREDIT_CARD]": r"\b(?:\d[ -]?){13,16}\b",
    "[PHONE]":       r"\b(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b",
}


def regex_backstop(text: str) -> str:
    for tag, pat in PATTERNS.items():
        text = re.sub(pat, tag, text)
    return text


# ---------------------------------------------------------------------------
# 4. The guardrail: model first (fuzzy PII like names), regex guarantees the rest
# ---------------------------------------------------------------------------
def guardrail(text: str) -> str:
    return regex_backstop(redact(text))


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        "Hi, I'm Maria Lopez, reach me at 312-555-7788 or maria@acme.io",
        "The quarterly review is on Tuesday in room 204.",          # no PII
        "Contact Dr. Aoife Ni Bhraonain at the Dublin office.",     # unusual name
        "Charge card 4552 5782 8410 7000, SSN 123-45-6789.",
    ]

    print("=" * 70)
    print("PLAIN REDACTION")
    print("=" * 70)
    for t in tests:
        print(f"IN : {t}")
        print(f"OUT: {redact(t)}\n")

    print("=" * 70)
    print("WITH CONFIDENCE (needs_review flags low-certainty outputs)")
    print("=" * 70)
    for t in tests:
        print(redact_with_confidence(t), "\n")

    print("=" * 70)
    print("FULL GUARDRAIL (model + regex backstop)")
    print("=" * 70)
    for t in tests:
        print(f"IN : {t}")
        print(f"OUT: {guardrail(t)}\n")