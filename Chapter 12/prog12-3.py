# Program 12.3: NLP program to divide a sentence into words using the word_tokenize() function.
# word tokenization
import nltk
nltk.download('punkt_tab') # no need if already downloaded
from nltk.tokenize import word_tokenize

text = 'The Taj Mahal is an ivory-white marble mausoleum in Agra, India.'
words = word_tokenize(text)  # words is a list
print(words)

# display word by word
for word in words:
    print(word)
