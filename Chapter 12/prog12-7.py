# Program 12.7: Write an NLP program to divide text into bigrams, trigrams, and N-grams:
# bigrams, trigrams and N-grams
import nltk
from nltk.tokenize import word_tokenize

text = "The Taj Mahal is in India."

# divide text into words or tokens
tokens = word_tokenize(text)
print('Tokens:\n', tokens)

# combine tokens into bigrams
obj = nltk.bigrams(tokens)
str_bigrams = list(obj)
print('Bigrams:\n', str_bigrams)

# combine tokens into trigrams
obj = nltk.trigrams(tokens)
str_trigrams = list(obj)
print('Trigrams:\n', str_trigrams)

# combine into N-grams
obj = nltk.ngrams(tokens, 4)  # here N is 4
str_ngrams = list(obj)
print('N-grams:\n', str_ngrams)
