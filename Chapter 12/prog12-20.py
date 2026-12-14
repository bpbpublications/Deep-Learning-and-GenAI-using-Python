# Program 12.20: Convert given corpus into vectors using CountVectorizer:
# BoW
from sklearn.feature_extraction.text import CountVectorizer

# Sample documents
corpus = [
    "I love Python",
    "Python is easy",
    "I love coding"
]

# Create CountVectorizer object
vectorizer = CountVectorizer()

# Learn vocabulary and transform documents
X = vectorizer.fit_transform(corpus)

# Display vocabulary
print("Vocabulary:")
print(vectorizer.vocabulary_)

# Display feature names
print("\nFeature Names:")
print(vectorizer.get_feature_names_out())

# Display BoW matrix 
print("\nBag of Words Matrix:")
print(X.toarray())





