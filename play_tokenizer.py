from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("ibm-granite/granite-3.3-2b-instruct")

# 1) ENCODE: text -> token IDs (numbers)
text = "Explain quantum computing"
ids = tok(text)["input_ids"]
print("Text:      ", text)
print("Token IDs: ", ids)
print("How many tokens:", len(ids))
print()

# # 2) SEE THE PIECES: what each ID actually is
tokens = tok.convert_ids_to_tokens(ids)
print("The pieces:", tokens)
print()

# 3) DECODE: numbers -> text (the round trip)
print("Decoded back:", tok.decode(ids))
print()

# 4) SUBWORD SPLITTING: watch a rare/long word get chopped up
for word in ["cat", "running", "antidisestablishmentarianism", "tokenization"]:
    pieces = tok.convert_ids_to_tokens(tok(word, add_special_tokens=False)["input_ids"])
    print(f"{word:35} -> {pieces}")
print()

# 5) VOCAB SIZE: how many distinct tokens the model knows
print("Vocabulary size:", tok.vocab_size)
print()

# 6) THE attention_mask + PADDING: batch two sentences of different lengths
batch = tok(["Hi", "Explain quantum computing in detail"], padding=True)
print("input_ids:     ", batch["input_ids"])
print("attention_mask:", batch["attention_mask"])