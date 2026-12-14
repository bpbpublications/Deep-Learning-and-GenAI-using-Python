# Program 12.21: Convert the given corpus into vectors using TfidfVectorizer: 
# TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer

# Sample documents
documents = [
    "I love Python",
    "Python is easy",
    "I love coding"
]

# Include single-character words like "I"
vectorizer = TfidfVectorizer()

# Learn vocabulary and transform documents
X = vectorizer.fit_transform(documents)

# Vocabulary
print("\nVocabulary:")
print(vectorizer.vocabulary_)

# Display feature names
print("Feature Names:")
print(vectorizer.get_feature_names_out())

# Display TF-IDF matrix
print("\nTF-IDF Matrix:")
print(X.toarray())





