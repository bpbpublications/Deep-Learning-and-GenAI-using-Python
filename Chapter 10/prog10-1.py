# Program 10.1: A Python program to create a CNN-type deep neural network to classify hand written digits into one of the 10 classes.
# Hand written digit recognition using Convolutional Neural Network
# import necessary libraries
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import InputLayer, Dense, Dropout, Flatten, Conv2D, MaxPooling2D
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

# load the MNIST dataset
# we will have 60,000 rows for training and 10,000 rows for testing
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# display shapes
print("Training data shape= ", x_train.shape)  # (60000,28,28)
print('Testing data shape= ', x_test.shape)  # (10000, 28, 28)

# display a piece of training data
# we can observe the 2D array with values from 0 to 255
print(x_train[10])

# let us display an image from a piece of training data
# these images are B&W. But they appear in some color
# by default while displayed using matplotlib.
data = x_train[10]  # 10th row in training data (counts from 0)
plt.imshow(data, cmap='gray')  # 3

# visualize first 12 images as subplots
no_images = 12
plt.figure(figsize=(10,10))
for i in range(no_images):
    plt.subplot(4,4, i+1)    
    plt.imshow(x_train[i], cmap='gray')    
plt.show()

# since these are all grayscale images, let us add 1 channel
# RGB images will have 3 channels.
x_train = np.expand_dims(x_train, -1)  # -1 adds new dimension at the end of array
x_test = np.expand_dims(x_test, -1)

# now check the shapes
print("Training data shape= ", x_train.shape)  # (60000,28,28,1)
print('Testing data shape= ', x_test.shape)  # (10000, 28, 28,1)

# the target values are from 0 to 9 which may represent 1 is more important than 0.
# Hence, convert targets (integers) to binary class matrices
# this is also called one hot encoding
# this is expected in multi class classification
y_train = tf.keras.utils.to_categorical(y_train, 10)  # there are 10 classes 
y_test = tf.keras.utils.to_categorical(y_test, 10)

# normalize the train and test data
x_train = x_train/255
x_test = x_test/255

# build our CNN model
model = Sequential()
model.add(InputLayer(shape = (28, 28, 1))),  
model.add(Conv2D(filters=32, kernel_size=(3, 3), activation='relu')) #32 filters, 3x3 convolution grid
model.add(Conv2D(filters=64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))  # to reduce overfitting
model.add(Flatten()) # convert into 1D to pass to our final layer
model.add(Dense(128, activation='relu'))  # hidden layer
model.add(Dropout(0.25))   # reduces overfitting
model.add(Dense(10, activation='softmax'))  # final output 10 classes

# summary
model.summary()

# compile the model
model.compile(loss='categorical_crossentropy',
             optimizer='adam',
             metrics= ['accuracy'])

# train the model - this took 5 minutes on my laptop with 32 GB ultra i7 
history = model.fit(x_train, y_train,
          batch_size=32,  # no. of samples. default is 32
          epochs=10,
          verbose=1,  # 0 = silent, 1 = progress bar, 2 = one line per epoch.
          validation_data=(x_test, y_test))

# evaluate the model
val_loss, val_acc = model.evaluate(x_test, y_test)
print(val_loss, val_acc)  # 0.032,  0.99

# plot the loss of the model
# training loss low, validation loss high -> overfitting
train_loss = history.history['loss']
val_loss = history.history['val_loss']

plt.plot(train_loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.title('Model Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

#  plot the accuracy
# both are high -> good
train_accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']

plt.plot(train_accuracy, label='Training Accuracy')
plt.plot(val_accuracy, label='Validation Accuracy')
plt.title('Model Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# save the model
model.save("predictdigits.keras")

# load the model when we want to use it on new data
model = tf.keras.models.load_model("predictdigits.keras")

# prediction 
# pip install opencv-python
import cv2
img = cv2.imread("E:/deep learning/test-6.png", cv2.IMREAD_GRAYSCALE)
print(img.shape) # (28, 28)
print(img.dtype) # unit8

# normalize image
img = img/255

img.shape

# add 1 channel
img_final = np.expand_dims(img, axis= (0, -1)) 
img_final.shape

# predict which image it is
# predvalue is an array of probabilities
predvalue = model.predict(img_final)
print(predvalue)

index = np.argmax(predvalue)  # find max probability
print(index)  # 6

# to display that image
plt.imshow(img, cmap='gray')
plt.axis('on')
plt.show()
