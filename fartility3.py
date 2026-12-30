from datasets import load_dataset
from transformers import AutoTokenizer
import tiktoken
import matplotlib.pyplot as plt
import numpy as np

# TOKENIZERS

tokenizers = {
    "Tiktoken": tiktoken.get_encoding("cl100k_base"),

    "Llama": AutoTokenizer.from_pretrained(
        "hf-internal-testing/llama-tokenizer"
    ),

    "Qwen": AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-0.5B"
    ),

    "Mistral": AutoTokenizer.from_pretrained(
        "mistralai/Mistral-7B-v0.1"
    ),

    "mBERT": AutoTokenizer.from_pretrained(
        "bert-base-multilingual-cased"
    )
}

# LANGUAGES

languages = {
    "Bengali": "bn",
    "Hindi": "hi",
    "Gujarati": "gu",
    "Tamil": "ta"
}

# TEST FIRST
TARGET_SENTENCES = 10000

# FINAL RUN
# TARGET_SENTENCES = 1000000

results = {}
# PROCESS EACH LANGUAGE

for lang_name, lang_code in languages.items():

    print("\n" + "=" * 50)
    print(f"Processing {lang_name}")
    print("=" * 50)

    dataset = load_dataset(
        "ai4bharat/samanantar",
        lang_code,
        split="train"
    )

    words = []
    sentence_count = 0

    for sample in dataset:

        text = sample["tgt"]

        words.extend(text.split())

        sentence_count += 1

        if sentence_count >= TARGET_SENTENCES:
            break

    total_words = len(words)

    print("Sentences:", sentence_count)
    print("Words:", total_words)

    results[lang_name] = {}

    for tok_name, tokenizer in tokenizers.items():

        print(f"Running {tok_name}...")

        total_tokens = 0

        if tok_name == "Tiktoken":

            for word in words:
                total_tokens += len(
                    tokenizer.encode(word)
                )

        else:

            for word in words:
                total_tokens += len(
                    tokenizer.tokenize(word)
                )

        fertility = total_tokens / total_words

        results[lang_name][tok_name] = fertility

        print(
            f"{tok_name}: "
            f"Tokens={total_tokens}, "
            f"Fertility={fertility:.4f}"
        )
# PRINT RESULTS TABLE

print("\n\nFINAL RESULTS")

for lang in results:

    print("\n" + lang)

    for tok in results[lang]:

        print(
            f"{tok:<10} "
            f"{results[lang][tok]:.4f}"
        )

# GROUPED BAR GRAPH

tokenizer_names = list(tokenizers.keys())
language_names = list(languages.keys())

x = np.arange(len(language_names))
width = 0.15

plt.figure(figsize=(12, 6))

for i, tok in enumerate(tokenizer_names):

    fertilities = [
        results[lang][tok]
        for lang in language_names
    ]

    plt.bar(
        x + i * width,
        fertilities,
        width,
        label=tok
    )

plt.xlabel("Languages")
plt.ylabel("Fertility")
plt.title(
    "Fertility Comparison Across Languages and Tokenizers"
)

plt.xticks(
    x + 2 * width,
    language_names
)

plt.legend()

plt.tight_layout()

plt.show()