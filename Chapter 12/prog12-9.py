# Program 12.9: Find stems of a list of words using SnowballStemmer.
# Snowball stemmer
from nltk.stem import SnowballStemmer

# create Porter stemmer class object
sbs = SnowballStemmer("english")

# stem a list of words
words =  ["playing", "studies", "connected", "running"]
for word in words:
    word_stem = sbs.stem(word)
    print('Word %s and its stem %s' % (word, word_stem))


