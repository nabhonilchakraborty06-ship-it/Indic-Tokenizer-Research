import tiktoken #eta library for various tokens
from transformers import (
    GPT2Tokenizer,
    BertTokenizer,
    XLMRobertaTokenizer,
    T5Tokenizer,
    AutoTokenizer
)
# 5 ta tokenizers dot oprator die amra access korlamm
# 1. OpenAI TikToken
enc = tiktoken.get_encoding("cl100k_base")
# 2. GPT2
gpt2 = GPT2Tokenizer.from_pretrained("gpt2")
# 3. BERT
bert = BertTokenizer.from_pretrained(
    "bert-base-uncased"
)
# 4. XLM-Roberta (multilingual)
xlm = XLMRobertaTokenizer.from_pretrained(
    "xlm-roberta-base"
)
# 5. T5
t5 = T5Tokenizer.from_pretrained(
    "t5-small"
)
#test korchi sentence
english = "I love machine learning"

bengali = "আমি মেশিন লার্নিং ভালোবাসি"
# PRINt korchi tokenn
print("\nGPT2 ")
print("English:")
print(gpt2.tokenize(english))

print("Bengali:")
print(gpt2.tokenize(bengali))


print("\n BERT ")
print("English:")
print(bert.tokenize(english))

print("Bengali:")
print(bert.tokenize(bengali))


print("\n XLM ")
print("English:")
print(xlm.tokenize(english))

print("Bengali:")
print(xlm.tokenize(bengali))


print("\n T5 ")
print("English:")
print(t5.tokenize(english))

print("Bengali:")
print(t5.tokenize(bengali))


print("\n TikToken ")
print("English IDs:")
print(enc.encode(english))

print("Bengali IDs:")
print(enc.encode(bengali))

# TOKEN COUNTS

print("\n========== TOKEN COUNTS ==========")

print("GPT2 English:",
      len(gpt2.tokenize(english)))

print("GPT2 Bengali:",
      len(gpt2.tokenize(bengali)))

print("BERT English:",
      len(bert.tokenize(english)))

print("BERT Bengali:",
      len(bert.tokenize(bengali)))

print("XLM English:",
      len(xlm.tokenize(english)))

print("XLM Bengali:",
      len(xlm.tokenize(bengali)))

print("T5 English:",
      len(t5.tokenize(english)))

print("T5 Bengali:",
      len(t5.tokenize(bengali)))

print("TikToken English:",
      len(enc.encode(english)))

print("TikToken Bengali:",
      len(enc.encode(bengali)))