# Program 12.12: Eliminate the stop words from an English sentence using NLP.
# understanding stop words and removing them from a sentence
import nltk

# download the stopwords 
nltk.download('stopwords')

import string
from nltk.corpus import stopwords

# create an obj that contains the stopwords in English language
obj = stopwords.words('english')

# find no of stopwords
len(obj)  # 198

# create a test sentence
text = 'Deep learning is the part of AI and people are crazy about it.'

# eliminate the punctuation in the form of characters and print them
no_punct = [char for char in text if char not in string.punctuation]

# print the above as a whole sentence
no_punct = ''.join(no_punct)
print(no_punct)

# split the sentence into words
words = no_punct.split()

# now eliminate stopwords using list comprehension
cleaned = [word for word in words if word.lower() not in obj]
print(cleaned)  # display remaining words after eliminating stop words




