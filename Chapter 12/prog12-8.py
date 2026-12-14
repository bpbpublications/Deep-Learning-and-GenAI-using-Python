# Program 12.8: Find stems of a list of words using PorterStemmer.
# Porter stemmer
from nltk.stem import PorterStemmer

# create Porter stemmer class object
pst = PorterStemmer()

# stem a list of words
words = ['connect', 'connected', 'connecting', 'connection', 'connections' ]
for word in words:
    word_stem = pst.stem(word)
    print('Word %s and its stem %s' % (word, word_stem))


