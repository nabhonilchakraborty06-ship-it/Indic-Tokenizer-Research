from datasets import load_dataset
from transformers import (
    GPT2Tokenizer,
    BertTokenizer,
    XLMRobertaTokenizer,
    T5Tokenizer
)
import tiktoken

import matplotlib.pyplot as plt
from collections import Counter
from wordcloud import WordCloud


# Load Bengali Dataset
dataset = load_dataset(
    "ai4bharat/samanantar",
    "bn"
)["train"]

# Load Tokenizers

gpt2 = GPT2Tokenizer.from_pretrained("gpt2")
bert = BertTokenizer.from_pretrained("bert-base-uncased")
xlm = XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")
t5 = T5Tokenizer.from_pretrained("t5-small")
enc = tiktoken.get_encoding("cl100k_base")


tokenizers = {
    "GPT2": lambda x: len(gpt2.tokenize(x)),
    "BERT": lambda x: len(bert.tokenize(x)),
    "XLM-R": lambda x: len(xlm.tokenize(x)),
    "T5": lambda x: len(t5.tokenize(x)),
    "TikToken": lambda x: len(enc.encode(x))
}


# Collect Bengali Words

unique_words = set()
word_freq = Counter()

N = 5000

for i in range(N):

    sentence = dataset[i]["tgt"]
    words = sentence.split()
    for word in words:
        unique_words.add(word)
        word_freq[word] += 1

print("Unique words:", len(unique_words))

# Average Tokens Per Word

print("\nAverage Tokens Per Word\n")

for name, tokenizer in tokenizers.items():
    total_tokens = 0
    for word in unique_words:
        total_tokens += tokenizer(word)
    avg = total_tokens / len(unique_words)
    print(f"{name}: {avg:.3f}")
from collections import defaultdict

token_groups = defaultdict(list)

# Put every word into its token-count bucket
for word in unique_words:

    tokens = gpt2.tokenize(word)

    token_count = len(tokens)

    token_groups[token_count].append(word)

# Create one file per token count
for token_count in token_groups:

    with open(
        f"token_{token_count}.txt",
        "w",
        encoding="utf-8"
    ) as file:

        for word in token_groups[token_count]:

            file.write(word + "\n")

print("Done")

# Token Distribution Graph

plt.figure(figsize=(10, 6))

for name, tokenizer in tokenizers.items():
    distribution = {}
    for word in unique_words:
        count = tokenizer(word)
        if count not in distribution:
            distribution[count] = 0
        distribution[count] += 1
    x = sorted(distribution.keys())
    y = [distribution[k] for k in x]
    plt.plot(x, y, marker="o", label=name)

plt.xlabel("Tokens Per Word")
plt.ylabel("Number of Bengali Words")
plt.title("Bengali Word Tokenization Distribution")
plt.legend()
plt.grid(True)

plt.show()
