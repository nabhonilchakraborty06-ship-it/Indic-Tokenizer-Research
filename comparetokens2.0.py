import tiktoken
import matplotlib.pyplot as plt

from transformers import (
    GPT2Tokenizer,
    BertTokenizer,
    XLMRobertaTokenizer,
    T5Tokenizer
)

# -------------------------
# Load tokenizers
# -------------------------
enc = tiktoken.get_encoding("cl100k_base")

gpt2 = GPT2Tokenizer.from_pretrained("gpt2")
bert = BertTokenizer.from_pretrained("bert-base-uncased")
xlm = XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")
t5 = T5Tokenizer.from_pretrained("t5-small")

# -------------------------
# Text samples
# -------------------------
english = "I love machine learning"
bengali = "আমি মেশিন লার্নিং ভালোবাসি"

# -------------------------
# Token counts storage
# -------------------------
models = ["GPT2", "BERT", "XLM-R", "T5", "TikToken"]

eng_counts = [
    len(gpt2.tokenize(english)),
    len(bert.tokenize(english)),
    len(xlm.tokenize(english)),
    len(t5.tokenize(english)),
    len(enc.encode(english))
]

ben_counts = [
    len(gpt2.tokenize(bengali)),
    len(bert.tokenize(bengali)),
    len(xlm.tokenize(bengali)),
    len(t5.tokenize(bengali)),
    len(enc.encode(bengali))
]
# Print results
print("\n========== TOKEN COUNTS ==========")
for i in range(len(models)):
    print(models[i], "English:", eng_counts[i], "| Bengali:", ben_counts[i])


# PLOT 1: Comparison bar chart

x = range(len(models))

plt.figure()
plt.bar(x, eng_counts)
plt.xticks(x, models)
plt.title("English Token Count Comparison")
plt.ylabel("Token Count")
plt.grid(True)
plt.show()

plt.figure()
plt.bar(x, ben_counts)
plt.xticks(x, models)
plt.title("Bengali Token Count Comparison")
plt.ylabel("Token Count")
plt.grid(True)
plt.show()

# -------------------------
# PLOT 2: Side-by-side comparison
# -------------------------
width = 0.35

plt.figure()
plt.bar([i - width/2 for i in x], eng_counts, width=width, label="English")
plt.bar([i + width/2 for i in x], ben_counts, width=width, label="Bengali")

plt.xticks(x, models)
plt.title("Tokenizer Comparison: English vs Bengali")
plt.ylabel("Token Count")
plt.legend()
plt.grid(True)
plt.show()