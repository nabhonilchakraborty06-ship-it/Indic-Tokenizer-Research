from datasets import load_dataset
from transformers import GPT2Tokenizer
from collections import defaultdict
import re

# ==========================
# LOAD DATASET
# ==========================

dataset = load_dataset(
    "ai4bharat/samanantar",
    "bn"
)["train"]

# ==========================
# LOAD GPT2 TOKENIZER
# ==========================

gpt2 = GPT2Tokenizer.from_pretrained("gpt2")

# ==========================
# EXTRACT BENGALI WORDS
# ==========================

unique_words = set()

N = 5000

for i in range(N):

    sentence = dataset[i]["tgt"]   # Bengali side

    # Only Bengali words
    words = re.findall(r'[\u0980-\u09FF]+', sentence)

    for word in words:
        unique_words.add(word)

print("Unique Bengali words:", len(unique_words))

# ==========================
# GROUP WORDS BY TOKEN COUNT
# ==========================

token_groups = defaultdict(list)

for word in unique_words:

    token_count = len(gpt2.tokenize(word))

    token_groups[token_count].append(word)

# ==========================
# CREATE FILES
# ==========================

for token_count, words in token_groups.items():

    filename = f"token_{token_count}.txt"

    with open(
        filename,
        "w",
        encoding="utf-8"
    ) as f:

        for word in sorted(words):

            f.write(word + "\n")

    print(
        f"{filename} created with {len(words)} words"
    )

print("\nAll files created successfully!")
