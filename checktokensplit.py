from transformers import AutoTokenizer

# Load GPT-2 tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

while True:

    word = input("\nEnter a word (or type exit): ")

    if word.lower() == "exit":
        break

    tokens = tokenizer.tokenize(word)

    print("\nWord:", word)
    print("Tokens:", tokens)
    print("Number of Tokens:", len(tokens))