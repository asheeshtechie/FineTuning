import torch
from transformers import pipeline

# Pick the device: Apple GPU if available, else CPU
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

pipe = pipeline(
    task="text-generation",
    model="ibm-granite/granite-3.3-2b-instruct",
    dtype=torch.float16,
    device=device,
)

output = pipe("Explain quantum computing in simple terms", max_new_tokens=200)
print(output[0]["generated_text"])