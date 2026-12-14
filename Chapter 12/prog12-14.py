# Program 12.14: A program to display the entities and their names in a given text:
# NER 
import spacy

# download en_core_web_sm only once
# alternately: python -m spacy download en_core_web_sm
spacy.cli.download("en_core_web_sm") 

# Load English model
nlp = spacy.load("en_core_web_sm")

text = """
Donald Trump visited India on February 24 and 25, 2020. 
He toured Ahmedabad, Agra, and New Delhi, alongside Prime Minister Narendra Modi.
"""

# Process text
doc = nlp(text)

print("Named Entities\n")

for entity in doc.ents:
    print(entity.text, " --> ", entity.label_)




