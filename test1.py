from wordcloud import WordCloud
import matplotlib.pyplot as plt

data = {
    "বাংলা": 100,
    "আমি": 80,
    "দেশ": 60
}

wc = WordCloud(
    width=800,
    height=400
).generate_from_frequencies(data)

plt.imshow(wc)
plt.axis("off")
plt.show()