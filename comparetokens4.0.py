from datasets import load_dataset
import tiktoken
import matplotlib.pyplot as plt

from transformers import (
    GPT2Tokenizer,
    BertTokenizer,
    XLMRobertaTokenizer,
    T5Tokenizer
)

# =========================
# LOAD TOKENIZERS
# =========================

print("Loading tokenizers...")

gpt2 = GPT2Tokenizer.from_pretrained("gpt2")

bert = BertTokenizer.from_pretrained(
    "bert-base-uncased"
)

xlm = XLMRobertaTokenizer.from_pretrained(
    "xlm-roberta-base"
)

t5 = T5Tokenizer.from_pretrained(
    "t5-small"
)

enc = tiktoken.get_encoding(
    "cl100k_base"
)

# =========================
# TOKENIZER DICTIONARY
# =========================

tokenizers = {
    "GPT2": gpt2,
    "BERT": bert,
    "XLM-R": xlm,
    "T5": t5,
    "TikToken": enc
}

# =========================
# LANGUAGES
# =========================

languages = {
    "bn": "Bengali",
    "as": "Assamese",
    "gu": "Gujarati"
}

# Start small for testing
N = 100

results = []

# MAIN PROCESSING

for lang_code, lang_name in languages.items():

    print("\n====================")
    print("Loading", lang_name)
    print("====================")

    dataset = load_dataset(
        "ai4bharat/samanantar",
        lang_code
    )

    train_data = dataset["train"]

    limit = min(
        N,
        len(train_data)
    )

    for tok_name, tok in tokenizers.items():

        print(
            f"\nRunning {tok_name} on {lang_name}"
        )

        total_eng = 0
        total_native = 0

        for i in range(limit):

            english = train_data[i]["src"]
            native = train_data[i]["tgt"]

            if tok_name == "TikToken":

                eng_tokens = len(
                    tok.encode(english)
                )

                native_tokens = len(
                    tok.encode(native)
                )

            else:

                eng_tokens = len(
                    tok.tokenize(english)
                )

                native_tokens = len(
                    tok.tokenize(native)
                )

            total_eng += eng_tokens
            total_native += native_tokens

        avg_eng = total_eng / limit
        avg_native = total_native / limit

        results.append(
            (
                lang_name,
                tok_name,
                avg_eng,
                avg_native
            )
        )

        print(
            f"English Avg = {avg_eng:.2f}"
        )

        print(
            f"{lang_name} Avg = {avg_native:.2f}"
        )

# PRINT FINAL RESULT

print("\n\nFINAL RESULTS")

for row in results:

    print(
        row[0],
        "|",
        row[1],
        "| English:",
        round(row[2], 2),
        "| Native:",
        round(row[3], 2)
    )

# =========================
# GRAPHS
# =========================

for tokenizer_name in tokenizers.keys():

    langs = []
    averages = []

    for row in results:

        if row[1] == tokenizer_name:

            langs.append(
                row[0]
            )

            averages.append(
                row[3]
            )

    plt.figure(
        figsize=(8, 5)
    )

    plt.bar(
        langs,
        averages
    )

    plt.title(
        f"{tokenizer_name} Average Token Count"
    )

    plt.xlabel(
        "Language"
    )

    plt.ylabel(
        "Average Tokens"
    )

    plt.grid(True)

    plt.show()