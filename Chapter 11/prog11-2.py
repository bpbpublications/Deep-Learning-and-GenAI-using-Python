# Program 11.2: Python program to read movie reviews from the IMDb dataset and do sentiment analysis by creating an RNN.
# sentiment analysis of movie reviews using RNN
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM

#NUM_WORDS = 10000  # we care about only most popular 10000 
# words in the dataset
#INDEX_FROM = 3 # word index offset

# load imdb dataset from keras datasets
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words= 10000, index_from=3)
print('Loaded dataset with training samples', len(x_train))   # 25000
print('Loaded dataset with testing samples', len(x_test))  # 25000

# display x_train[0]
print('Review:\n', x_train[0])  # displays integers
print('Label:\n', y_train[0])  # 1-> positive review

# reverse lookup to display x_train[0] as words
# downlad imdb word index file that contains words and their indexes
word_to_id = imdb.get_word_index()

# read word and its index into key-value pairs.
# create the dictionary with these key-value pairs
word_to_id = {k:(v+3) for k,v in word_to_id.items()}

# assign ids to these special words
word_to_id["<PAD>"] = 0
word_to_id["<START>"] = 1
word_to_id["<UNK>"] = 2

# reverse the key-value pairs in the dictionary so that
# it contains value-keys, i.e. index and its word.
id_to_word = {value:key for key,value in word_to_id.items()}

# join all the words and display
print(' '.join(id_to_word[id] for id in x_train[0] ))

# Truncate and pad the review sequences to a maximum of 200 words only
x_train = sequence.pad_sequences(x_train, maxlen=200) 
x_test = sequence.pad_sequences(x_test, maxlen=200) 

# find the length of a review now
len(x_train[0])  # 200

# Build the model 
model = Sequential() 

# embedding layer recognizes 10000 unique words and 
# converts each word into a vector of 64 values 
model.add(Embedding(input_dim=10000, output_dim=64)) 

# LSTM contains 64 memory cells or neurons
model.add(LSTM(64, return_sequences=True))

# another LSTM with 32 outputs
model.add(LSTM(32))

# gives single output as probability
model.add(Dense(1, activation='sigmoid'))

# compile the model
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy']) 

#Train the model
# took 40 minutes for 5 epochs on my ultra i7 32 GB laptop
history = model.fit(x_train, y_train, 
         batch_size=64,
         epochs=5,
         verbose=1,
         validation_data = (x_test, y_test))

# evaluate the model
val_loss, val_acc = model.evaluate(x_test, y_test)
print(val_loss, val_acc)  # 0.40   0.85

# F1 score
pred_probs = model.predict(x_test)

y_pred = (pred_probs > 0.5).astype(int)

from sklearn.metrics import accuracy_score, f1_score

print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

#Plot Accuracy Graph
import matplotlib.pyplot as plt
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')

plt.legend(['Train','Validation'])
plt.show()

#Plot Loss Graph
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')

plt.legend(['Train','Validation'])
plt.show()

# predict sentiment from our own reviews
# all reviews in IMDB are in lower case without punctuation marks
# review = "i really liked the movie and had fun"
review = "This movie was not good and I cannot suggest this to any one. It is a waste of time to watch this movie"

# convert the review into lower case
review = review.lower()

# remove any punctuations from the review
import string

# maketrans() creates a table where ' ' replaces punctuation marks 
review = review.translate(str.maketrans('', '', string.punctuation))

print(review)

# the words in review are converted into integers and stored in tmp
tmp=[]
for word in review.split(" "):
    tmp.append(word_to_id[word])

# make tmp having 200 length by padding zeros
tmp = sequence.pad_sequences([tmp], maxlen=200) 

print(tmp)  # tmp is 2D array. Its shape is (1, 200) 

# predict the sentiment
result = model.predict(tmp)  # result is a 2D array

result = result[0][0]  # take the element from 2D array
print('Sentiment= ', result)  # 0.8365

if result>0.5: print("Positive review")
else: print("Negative review")
