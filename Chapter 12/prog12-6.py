# Program 12.6: Write an NLP program to divide text into sub-words.
# sub-word tokenization
# pip install transformers
from transformers import BertTokenizer

# Load pretrained BERT tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

text = "unhappiness is a key to downfall."

# Perform sub-word tokenization
tokens = tokenizer.tokenize(text)

print("\nSub-word Tokens:")
print(tokens)
