# Program 12.16: Creating word vectors using Word2Vec converter in NLP:
# word embeddings using Word2Vec
from gensim.models import Word2Vec

# take a corpus(group of sentences) in the form of words
sentences = [
    ["i", "love", "deep", "learning"],
    ["deep", "learning", "is", "interesting"], 
    ["artificial", "intelligence", "includes", "deep", "learning"]
]

# create Word2Vec model
model = Word2Vec(
    sentences, # train the model on these sentences
    vector_size=25,  # final output vector size
    window=2,  # consider 2 words before and after every word
    min_count=1 # keeps every word appearing at least once.    
)

# index_to_key property gives words
print("Vocabulary:")
print(model.wv.index_to_key)

# display numeric vector for a single word ‘deep’
print("\nVector for 'deep':")
print(model.wv["deep"])

# display the size of vector
print("\nLength of vector:")
print(len(model.wv["deep"]))

# find Similar words to ‘deep’
print("\nWords similar to 'deep':")
print(model.wv.most_similar("deep"))

# How much similarity between ‘deep’ and ‘learning’
print("\nSimilarity between deep and learning:")
print(model.wv.similarity("deep", "learning"))



