# Program 12.15: A program to do dependency parsing on a given sentence.
# parsing
import spacy

# load the model
model = spacy.load("en_core_web_sm")

# provide sample sentence to the model
sentence = model("My employer gave me promotion.")

for token in sentence:
    # display the token, dependency and header    
    print("%15s %15s %15s" % (token.text,
          token.dep_,
          token.head.text))




