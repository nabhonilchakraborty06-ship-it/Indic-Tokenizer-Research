from wordcloud import WordCloud
import matplotlib.pyplot as plt

word_freq = {}

with open(
    "bengali_word_frequency.txt",
    "r",
    encoding="utf-8"
) as f:

    for line in f:

        parts = line.strip().split("\t")

        if len(parts) == 2:

            word = parts[0]
            freq = int(parts[1])

            word_freq[word] = freq

wordcloud = WordCloud(
    font_path="NotoSansBengali_Condensed-Regular.ttf",
    width=1600,
    height=800,
    background_color="white"
).generate_from_frequencies(word_freq)

wordcloud.to_file("bengali_wordcloud.png")

plt.figure(figsize=(16, 8))
plt.imshow(wordcloud)
plt.axis("off")
plt.title("Bengali Word Cloud")

plt.show()

print("Word cloud saved as bengali_wordcloud.png")