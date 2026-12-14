# Program 9.1: A Python program to create a deep neural network using scikit-learn and TensorFlow to classify the wine type into one of the 3 classes.
# A deep neural network to classify wine into one the 3 classes
# load wine dataset from scikit learn datasets
from sklearn.datasets import load_wine
wine = load_wine()

# separate features and target classes
X = wine.data
y = wine.target

# display the feature names and target names
print('Feature names:')
print(wine.feature_names)

print('Target names:')
print(wine.target_names)

# Load the wine dataset into a DataFrame
wine_data = load_wine(as_frame=True)
df = wine_data.frame
# display the first 5 rows
print(df.head())

# Understand the Dataset
print("Feature Shape:", X.shape)  # (178, 13)
print("Target Shape:", y.shape)  # (178,)

# how many unique classes are there in the target
# convert array y into set and count
len(set(y))  # 3

# display first 5 rows of the data after converting into data frame
import pandas as pd
df = pd.DataFrame(X, columns=wine.feature_names)
df['target'] = y
df.head()

# find out how many rows in each wine class in the target column
# group by the column and get the size of each group
class_counts = df.groupby('target').size()
print(class_counts)

# find no. of NaN values column-wise
df.isna().sum()  # no NaNs

# to display alcohol content depending on wine class
import seaborn as sns
import matplotlib.pyplot as plt
sns.histplot(df, x='alcohol', hue='target', bins=20, element='step' )
plt.title("Alcohol content by wine type")
plt.show()

# correlation between columns
# create a correlation matrix
cm = df.corr()

# display correlation matrix in the form of heatmap
# this is useful to understand the relationship between cols
plt.figure(figsize = (12, 10))
sns.heatmap(
    cm,
    annot=True,
    cmap='coolwarm'
)

plt.show()

# split the data into training and test data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# scale the data
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(X_train.shape[1:])  # (13,)
# build the model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import InputLayer, Dense, Dropout 

model = Sequential([
    # input layer
    InputLayer(shape = X_train.shape[1:]),    
    # first hidden layer
    Dense(128, activation='relu'),
    # dropout layer
    Dropout(0.3),
    # second hidden layer
    Dense(64, activation='relu'),
    Dropout(0.3),
    # third hidden layer
    Dense(32, activation='relu'),       
    # output layer
    Dense(3, activation='softmax')

])

# compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# view model summary
model.summary()

# train the network
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

# plot accuracy graph
import matplotlib.pyplot as plt
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')
plt.legend(['Training Accuracy', 'Validation Accuracy'])
plt.show()

# plot loss graph
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend(['Training Loss', 'Validation Loss'])
plt.show()

# Make Predictions
y_prob = model.predict(X_test)
print(y_prob[:5])  # display the first 5 rows

# find position number of maximum probability in each row
import numpy as np
y_pred = np.argmax(y_prob, axis=1)

# accuracy score
from sklearn.metrics import accuracy_score
print("Accuracy Score:")
print(accuracy_score(y_test, y_pred))

#Classification Report
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

# create confusion Matrix
from sklearn.metrics import confusion_matrix
cm =confusion_matrix(y_test, y_pred)
print(cm)

# display confusion matrix as heatmap
import seaborn as sns
sns.heatmap(cm, annot=True)           

plt.xlabel("Predicted Classes")
plt.ylabel("True Classes")
plt.title("Confusion Matrix")

plt.show()

# predict another way
# get user input and predict the wine class
import numpy as np
features =[]
feature_names = list(df.columns[:13])

for i in feature_names:
    val = float(input('Enter value for %s: ' %(i)))
    features.append(val)

# scale the features using StandardScaler
user_input = scaler.transform([features])

probs = model.predict(user_input)
pred_class = np.argmax(probs) 
print('Predicted wine class: ', pred_class)
