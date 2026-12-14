# Program 12.13: Write a program to find the parts of speech of words in a sentence:
# POS tagging
import nltk
from nltk.tokenize import word_tokenize
sentence = "The cat jumped on the white rats"

# break the sentence into words
words = word_tokenize(sentence)
print(words)

# download averaged_perceptron_tagger_eng for finding POS tags
nltk.download('averaged_perceptron_tagger_eng')

# find the POS tags for given sentence
tags = nltk.pos_tag(words)
print(tags)




