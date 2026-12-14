# Program 11.1: A Python program to create an RNN that is trained on a corpus and then used to predict the next word within a sentence.
# Creating a RNN for predicting the next word in a sentence.

# take some sample training data
corpus = [
    "deep learning is powerful",
    "deep learning is fun",
    "machine learning is powerful",
    "machine learning is useful",
    "artificial intelligence is the future",
    "deep neural networks are powerful"    
]

# tokenize the text - convert words into numbers
from tensorflow.keras.preprocessing.text import Tokenizer
tokenizer = Tokenizer()
tokenizer.fit_on_texts(corpus)

# since the word indexes are starting from 1 onwards, 
# later we need index 0 also, we have to add 1. 
total_words = len(tokenizer.word_index) + 1

print("Vocabulary Size:", total_words)
print(tokenizer.word_index)

# create sequences for training
input_sequences = []

for line in corpus:
    token_list = tokenizer.texts_to_sequences([line])[0]

    for i in range(1, len(token_list)):
        sequence = token_list[:i+1]
        input_sequences.append(sequence)

print(input_sequences)

# pad sequences - all sequences must have same length
# first find max length
max_sequence_len = max(len(seq) for seq in input_sequences)
print(max_sequence_len)  # 5

# then add 0s before the sequence to equate to 5
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
input_sequences = np.array(
    pad_sequences(
        input_sequences,
        maxlen=max_sequence_len,
        padding='pre' # here keras starts from index 0
    )
)

# to observe the input sequences
print(input_sequences)

# split the sequences into X and y
# the target y will be the last one in the sequence
X = input_sequences[:, :-1]
y = input_sequences[:, -1]

# one-hot encoding
# because the output may belong to one of the words (or classes) in the corpus
from tensorflow.keras.utils import to_categorical
y = to_categorical(y, num_classes=total_words)

print(X.shape)
print(y.shape)

# build RNN
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
model = Sequential()

model.add(
    Embedding(
        input_dim=total_words,
        output_dim=10,
        input_length=max_sequence_len-1
    )
)

model.add(
    LSTM(100)
)

model.add(
    Dense(total_words, activation='softmax')
)

# compile the model
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# train the model
history = model.fit(X, y, epochs=300, verbose=1)

# predict the next word
def predict_next_word(test_text):

    token_list = tokenizer.texts_to_sequences([test_text])[0]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len-1,
        padding='pre'
    )

    predicted = model.predict(token_list)  

    predicted_word_index = np.argmax(predicted)

    for word, index in tokenizer.word_index.items():        
        if index == predicted_word_index:
            return word

    return None

# test it by giving the word: machine
print(predict_next_word("machine"))  # gives 'learning'
