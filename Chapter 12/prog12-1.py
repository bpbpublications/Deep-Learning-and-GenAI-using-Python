# Program 12.1: Write a Python program to clean the text using NLP concepts.
import re
import string

# function to clean text
def clean_text(text):

    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)

    # Remove URLs (http, https, www)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)

    # Remove tabs
    text = text.replace('\t', ' ')

    # Remove newlines
    text = text.replace('\n', ' ')

    # Remove carriage returns
    text = text.replace('\r', ' ')

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove numbers (optional)
    text = re.sub(r'\d+', ' ', text)

    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    # Remove leading andtrailing spaces
    text = text.strip()

    return text

# sample multiline text

sample = """
<html>
Hello!!! Welcome to NLP.

Visit https://www.datatechs.in for more information.

Contact us at info@example.com

Python\tis awesome.

Machine Learning\nis interesting.

Price = $450.
</html>
"""

# call the function to clean the sample text
cleaned = clean_text(sample)

print("\nCLEANED TEXT")
print("--------------")
print(cleaned)
