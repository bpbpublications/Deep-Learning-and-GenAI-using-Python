# Program 12.2: An NLP program to divide the text into individual sentences using the sent_tokenize() function.
# sentence tokenization
import nltk
nltk.download('punkt_tab') 
from nltk.tokenize import sent_tokenize

text = '''The Taj Mahal is an ivory-white marble mausoleum in Agra, India. 
It was built during 17th century by Mughal Emperor Shah Jahan.
It is recognized as a UNESCO World Heritage Site and one of the Seven Wonders of the world.'''

sentences = sent_tokenize(text)  # sentences is a list

# display sentence by sentence
for sentence in sentences:
    print(sentence)
