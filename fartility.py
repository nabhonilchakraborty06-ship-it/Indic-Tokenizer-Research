from datasets import load_dataset
import tiktoken
import matplotlib.pyplot as plt

# ------------------------
# TOKENIZER
# ------------------------

enc = tiktoken.get_encoding("cl100k_base")

# ------------------------
# LANGUAGES
# ------------------------

languages = {
    "Bengali": "bn",
    "Hindi": "hi",
    "Gujarati": "gu",
    "Tamil": "ta"
}

# Professor asked for 1 million sentences
TARGET_SENTENCES = 1_000_000

fertilities = []

# ------------------------
# PROCESS
# ------------------------

for lang_name, lang_code in languages.items():

    print(f"\nProcessing {lang_name}...")

    dataset = load_dataset(
        "ai4bharat/samanantar",
        lang_code,
        split="train"
    )

    total_words = 0
    total_tokens = 0
    sentence_count = 0

    for sample in dataset:

        text = sample["tgt"]

        sentence_count += 1

        words = text.split()

        total_words += len(words)

        for word in words:
            total_tokens += len(enc.encode(word))

        if sentence_count >= TARGET_SENTENCES:
            break

    fertility = total_tokens / total_words

    fertilities.append(fertility)

    print("Sentences :", sentence_count)
    print("Words     :", total_words)
    print("Tokens    :", total_tokens)
    print("Fertility :", round(fertility, 4))

# ------------------------
# FINAL RESULTS
# ------------------------

print("\nFINAL RESULTS")

for lang, fert in zip(languages.keys(), fertilities):
    print(f"{lang}: {fert:.4f}")

# ------------------------
# GRAPH
# ------------------------

plt.figure(figsize=(8,5))

plt.bar(
    list(languages.keys()),
    fertilities
)

plt.xlabel("Language")
plt.ylabel("Fertility")
plt.title("Tiktoken Fertility Across Languages (1M Sentences)")

plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.show()
