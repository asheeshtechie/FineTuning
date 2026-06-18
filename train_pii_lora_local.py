"""
train_pii_lora_local.py
-----------------------
Fine-tune Granite for PII redaction LOCALLY on an Apple Silicon Mac (M1/M2/M3),
using PLAIN LoRA on the MPS backend (no bitsandbytes / no 4-bit quantization).

Prereqs:
    pip install torch transformers datasets trl peft accelerate
    python generate_pii_dataset.py        # creates train.jsonl + val.jsonl first

Run:
    python train_pii_lora_local.py

Output:
    ./granite-pii-lora/   <- the trained LoRA adapter (a few MB), load it in Part 5.

NOTE ON GRANITE: we feed the data as prompt/completion (not a single `messages`
list) so that loss is masked to the assistant turn automatically — Granite's
chat template lacks the {% generation %} markers that `assistant_only_loss`
needs, so this is the robust path.
"""

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_NAME = "ibm-granite/granite-3.3-2b-instruct"
OUTPUT_DIR = "granite-pii-lora"

assert torch.backends.mps.is_available(), "MPS not available — are you on Apple Silicon with a recent PyTorch?"
print("Training on device: mps")

# ---------------------------------------------------------------------------
# 1. Load the data and reshape messages -> prompt/completion
#    prompt     = system + user turns   (masked out of the loss)
#    completion = the assistant turn    (the only part that is graded)
# ---------------------------------------------------------------------------
raw = load_dataset("json", data_files={"train": "train.jsonl", "validation": "val.jsonl"})

def to_prompt_completion(example):
    msgs = example["messages"]
    return {"prompt": msgs[:-1], "completion": [msgs[-1]]}

ds = raw.map(to_prompt_completion, remove_columns=["messages"])
print(ds)
print("Example prompt:    ", ds["train"][0]["prompt"])
print("Example completion:", ds["train"][0]["completion"])

# ---------------------------------------------------------------------------
# 2. Tokenizer + model (bfloat16 to halve memory; ~4 GB for a 2B model)
# ---------------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,          # float32 is numerically STABLE on MPS.
    # NOTE: bfloat16 causes NaN losses on Apple's MPS backend during training.
)
model.config.use_cache = False    # required when using gradient checkpointing

# ---------------------------------------------------------------------------
# 3. LoRA config — train ~1% of params. "all-linear" avoids guessing module names.
# ---------------------------------------------------------------------------
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear",
)

# ---------------------------------------------------------------------------
# 4. Training config (tuned for a small dataset on a memory-limited Mac)
# ---------------------------------------------------------------------------
sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=1,       # keep tiny on MPS
    gradient_accumulation_steps=8,       # effective batch size = 1 * 8 = 8
    learning_rate=2e-4,                  # a bit bold — fine for LoRA
    lr_scheduler_type="cosine",
    warmup_steps=10,
    max_length=256,                      # our examples are short; caps memory
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    bf16=False,                          # don't let the Trainer manage mixed precision on MPS
    fp16=False,                          # the model is already loaded in bf16
    dataloader_pin_memory=False,         # avoids an MPS warning
    optim="adamw_torch",                 # NOT a bitsandbytes optimizer (Mac-safe)
    report_to="none",
    completion_only_loss=True,           # mask the prompt; grade only the completion
)

# ---------------------------------------------------------------------------
# 5. Train
# ---------------------------------------------------------------------------
trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],
    peft_config=lora_config,             # SFTTrainer wraps the model with LoRA
    processing_class=tokenizer,
)

trainer.train()

# ---------------------------------------------------------------------------
# 6. Save the adapter (small) + tokenizer
# ---------------------------------------------------------------------------
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\nSaved LoRA adapter to ./{OUTPUT_DIR}/")