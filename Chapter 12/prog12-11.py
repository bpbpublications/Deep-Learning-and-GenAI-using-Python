# Program 12.11: Finding root words of a list of given words using WordNetLemmatizer.
# word net lemmatizer
# for lemmatization, it needs total dictionary as it gives correct root word
import nltk
nltk.download('wordnet')
from nltk.stem import WordNetLemmatizer

# take a list of words
words = ['run', 'running', 'ran']

# create WordNet lemmatizer object and then call lemmatize()
wnl = WordNetLemmatizer()

for word in words:
    word_lemma = wnl.lemmatize(word)
    print(word, " : ", word_lemma)



