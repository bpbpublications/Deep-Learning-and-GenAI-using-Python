# Program 12.10: Finding root words of a list of words using Lancaster stemmer.
# Lancaster stemmer
from nltk.stem import LancasterStemmer

# create Porter stemmer class object
lcs = LancasterStemmer()

# stem a list of words
words =  ["playing", "studies", "connected", "running"]
for word in words:
    word_stem = lcs.stem(word)
    print('Word %s and its stem %s' % (word, word_stem))


