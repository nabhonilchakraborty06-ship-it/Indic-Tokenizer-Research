import tiktoken
import matplotlib.pyplot as plt

from transformers import (
    GPT2Tokenizer,
    BertTokenizer,
    XLMRobertaTokenizer,
    T5Tokenizer
)
# Load tokenizers
enc = tiktoken.get_encoding("cl100k_base")
gpt2 = GPT2Tokenizer.from_pretrained("gpt2")
bert = BertTokenizer.from_pretrained("bert-base-uncased")
xlm = XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")
t5 = T5Tokenizer.from_pretrained("t5-small")
# Text samples
english = "I love machine learning"
bengali = "আমি মেশিন লার্নিং ভালোবাসি"
# Model names
models = ["GPT2", "BERT", "XLM-R", "T5", "TikToken"]
# English token counts
eng_counts = [
    len(gpt2.tokenize(english)),
    len(bert.tokenize(english)),
    len(xlm.tokenize(english)),
    len(t5.tokenize(english)),
    len(enc.encode(english))
]
# Bengali token counts
ben_counts = [
    len(gpt2.tokenize(bengali)),
    len(bert.tokenize(bengali)),
    len(xlm.tokenize(bengali)),
    len(t5.tokenize(bengali)),
    len(enc.encode(bengali))
]
# Print token counts
print("\n========== TOKEN COUNTS ==========")

for i in range(len(models)):
    print(
        models[i],
        "| English:", eng_counts[i],
        "| Bengali:", ben_counts[i]
    )
# Print actual Bengali tokens
print("\n========== BENGALI TOKENS ==========")

print("\nGPT2 Tokens:")
print(gpt2.tokenize(bengali))

print("\nBERT Tokens:")
print(bert.tokenize(bengali))

print("\nXLM-R Tokens:")
print(xlm.tokenize(bengali))

print("\nT5 Tokens:")
print(t5.tokenize(bengali))

print("\nTikToken Tokens:")
print(enc.encode(bengali))
# Comparison Graph
x = range(len(models))
width = 0.35
plt.figure(figsize=(10, 5))
# English bars
plt.bar(
    [i - width/2 for i in x],
    eng_counts,
    width=width,
    label="English"
)
# Bengali bars
plt.bar(
    [i + width/2 for i in x],
    ben_counts,
    width=width,
    label="Bengali"
)
# Labels and title
plt.xticks(x, models)
plt.ylabel("Token Count")
plt.title("English vs Bengali Token Comparison")

plt.legend()
plt.grid(True)

plt.show()