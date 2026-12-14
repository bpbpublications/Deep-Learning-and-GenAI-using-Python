# Program 5.1: A Python program using TensorFlow to create a neural network that classifies the mails into spam or not spam.
# A simple Artificial Neural Network (ANN) to classify spam or ham
# download the dataset from kaggle using the following URL
# https://www.kaggle.com/datasets/ucimachinelearning/email-spam-classification-dataset

# pip install kagglehub
import kagglehub

# Download latest version
path = kagglehub.dataset_download("ucimachinelearning/email-spam-classification-dataset")

print("Path to dataset files:", path)
# output: C:\Users\nages\.cache\kagglehub\datasets\ucimachinelearning\email-spam-classification-
# dataset\versions\1
# copy that emails.csv file into D:/py/ folder to access it easily

import pandas as pd
emails = pd.read_csv("d:/py/email_data.csv")
emails.head()

# find out no. of rows and cols
print(emails.shape)  # (5572, 2)

# find out how many NaN (or empty) values are there
emails.isna().sum()

# display how many are spam and how many are ham mails
import matplotlib.pyplot as plt
import seaborn as sns
sns.countplot(x='Category', data=emails, stat="percent")
plt.show()

# word cloud is a visual representation of text where the size of 
# each word indicates its frequency or importance.
# pip install wordcloud
# display spam words
from wordcloud import WordCloud

Spam_Messages = emails['Message'].where(emails['Category']=='spam')
email_corpus = Spam_Messages.to_string()
wc = WordCloud(background_color='black', max_words=100, width=800, height=400).generate(email_corpus)
plt.imshow(wc)
plt.title('word cloud for spam emails')
plt.axis('off')
plt.show()

# similarly we can see word cloud for non-spam mails

# convert the Category into 0 or 1
emails['Category'] = emails['Category'].map({'ham':0,'spam':1})

# split the data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(emails['Message'], emails['Category'], test_size=0.2)

# Vectorization: Remove stop words, cap features at 5000, and include bigrams
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
X_train1 = vectorizer.fit_transform(X_train)
X_test1 = vectorizer.transform(X_test)

# create the ANN model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense

model = Sequential()
model.add(Input(shape=(X_train1.shape[1],)))
model.add(Dense(128, activation = 'relu'))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(1, activation= 'sigmoid'))

# compile the model
model.compile(optimizer = 'adam',
              loss = 'binary_crossentropy',
              metrics= ['accuracy'])

# train the model
model.fit(X_train1, y_train, epochs=10, batch_size= 32)

# Evaluate the model 
loss, accuracy = model.evaluate(X_test1, y_test)
print("Accuracy:", accuracy)  # 0.9843
print("loss:", loss)        

# Testing the model with new data
testmail = "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to get your reward"

# vectorize the mail
testmail_converted = vectorizer.transform([testmail])

# call predict() method on the converted mail
prediction = model.predict(testmail_converted)

# display the result from the model
print("Predicted probability= ", prediction)
if prediction[0][0]>=0.5:   # since ham=0, spam=1
    print("It is spam")
else:
    print("It is not spam")
