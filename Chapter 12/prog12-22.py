# Program 12.22: Download the amazon products reviews, clean them and train your deep learning model on them in order to predict the sentiments involved in the reviews. 
# Sentiment analysis of amazon reviews

import re
# nltk.download('stopwords')
from nltk.corpus import stopwords
import string

# load the data
import pandas as pd
amazon_data = pd.read_csv(
  'D:/py/amazon_review_polarity_csv/amazon_review_polarity_csv/train.csv',
  names=['sentiment', 'title', 'review']
)
# store review text into X
X = amazon_data.review

# convert 1 into Negative review and 2 into positive review
y = amazon_data.sentiment.replace({1:'Neg', 2:'Pos'})

print("No. of reviews= ", len(X))  # 3600000 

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

    # Remove leading and trailing spaces
    text = text.strip()
    
    # convert into lower case
    text = text.lower()

    return text

# clean the reviews text. this may take a few minutes 
X = X.apply(lambda txt: clean_text(txt))

# convert text to numbers using TfidfVectorizer 
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(stop_words=stopwords.words('english'), max_features=10000)
X = vectorizer.fit_transform(X)

# split the data as training and testing sets
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# we are using SVC model. This will take several minutes
from sklearn.svm import LinearSVC
clf = LinearSVC()
clf.fit(x_train, y_train)

# find accuracy score
clf.score(x_test, y_test)  # 0.87

# Create confusion matrix to know where our model failed
y_predicted = clf.predict(x_test)
# here, y_test is truth and y_predicted is predicted values.
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_predicted)
print(cm)

# the above matrix can be shown as plot in seaborn
import seaborn as sns
import matplotlib.pyplot as plt
plt.Figureure(Figuresize = (10, 7))
sns.heatmap(cm, annot=True)
plt.xlabel('Truth')
plt.ylabel('Predicted')

# make prediction for our own reviews
review1 = "The mobile phone I purchased from amazon is not upto the mark"
review2 = "i really liked the product and it is smoothly operating"
x1 = vectorizer.transform([review1, review2]).toarray()
# call model's predict()
clf.predict(x1)   # ['Neg', 'Pos']






