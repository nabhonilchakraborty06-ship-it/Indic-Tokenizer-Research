from datasets import load_dataset

languages = [
    "as",  # Assamese
    "gu",  # Gujarati
    "hi",  # Hindi
    "kn",  # Kannada
    "ml",  # Malayalam
    "mr",  # Marathi
    "or",  # Odia
    "ta",  # Tamil
    "te"   # Telugu
]

for lang in languages:
    print(f"Downloading {lang}...")
    dataset = load_dataset("ai4bharat/samanantar", lang)

    print(f"{lang} downloaded!")
    print("Rows:", len(dataset["train"]))