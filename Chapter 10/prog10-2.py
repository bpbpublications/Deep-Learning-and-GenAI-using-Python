# Program 10.2: A python program to create a CNN that can classify images of dogs and cats.
# dogs and cats image classification using CNN
# download the dataset from: 
# https://www.microsoft.com/en-us/download/details.aspx?id=54765
# by clicking on download button. Then unzip the file to have a folder 'PetImages'

# find corrupted images and delete them
# pip install pillow
from PIL import Image
import os

bad_files = []

dataset = "E:/deep learning/PetImages"   # change to your actual train folder

for root, dirs, files in os.walk(dataset):
    for file in files:

        path = os.path.join(root, file)

        try:
            with Image.open(path) as img:
                img.load()

        except Exception as e:
            print("Bad file:", path)
            print("ERROR:", e)
            bad_files.append(path)
            os.remove(path)  # delete bad file

print("\nTotal bad files deleted:", len(bad_files))
            
# split the data into 80% and 20%
# dataset -> 1. train ->Dog, Cat, 2. val -> Dog, Cat.
# pip install split-folders
import splitfolders

splitfolders.ratio(
    "E:/deep learning/PetImages",          # input folder
    output="E:/deep learning/dataset",    # output folder
    seed=42,
    ratio=(0.8, 0.2)    # 80% train, 20% test
)

# visualize first 10 cat images as subplots
import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# 1. Setup the directory path
folder_path = 'E:/deep learning/dataset/train/Cat'

# 2. Filter for .jpg files and grab the first 10
# We use a list comprehension to look for files ending in .jpg
all_files = os.listdir(folder_path)
jpg_files = [f for f in all_files if f.lower().endswith('.jpg')][:10]

# 3. Create a figure for plotting
plt.figure(figsize=(20, 10))

for i, filename in enumerate(jpg_files):
    # Construct the full path to the image
    img_path = os.path.join(folder_path, filename)
    
    # Read the image using matplotlib instead of OpenCV
    img = mpimg.imread(img_path)
    
    # Create a 2x5 grid
    plt.subplot(2, 5, i + 1)
    plt.imshow(img)
    plt.title(f"Image {i+1}")
    plt.axis('off')  # Hide pixel coordinates

plt.tight_layout()
plt.show()

# visualize first 10 dog images as subplots
import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# 1. Setup the directory path
folder_path = 'E:/deep learning/dataset/train/Dog'

# 2. Filter for .jpg files and grab the first 10
# We use a list comprehension to look for files ending in .jpg
all_files = os.listdir(folder_path)
jpg_files = [f for f in all_files if f.lower().endswith('.jpg')][:10]

# 3. Create a figure for plotting
plt.figure(figsize=(20, 10))

for i, filename in enumerate(jpg_files):
    # Construct the full path to the image
    img_path = os.path.join(folder_path, filename)
    
    # Read the image using matplotlib instead of OpenCV
    img = mpimg.imread(img_path)
    
    # Create a 2x5 grid
    plt.subplot(2, 5, i + 1)
    plt.imshow(img)
    plt.title(f"Image {i+1}")
    plt.axis('off')  # Hide pixel coordinates

plt.tight_layout()
plt.show()

# data augmentation
from tensorflow.keras.preprocessing.image import ImageDataGenerator
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(
    rescale=1./255
)

train_generator = train_datagen.flow_from_directory(
    'E:/deep learning/dataset/train',
    target_size=(150,150),
    batch_size=32,
    class_mode='binary'
)

test_generator = test_datagen.flow_from_directory(
    'E:/deep learning/dataset/val',
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

# see how the images are labelled by the train_generator
print(train_generator.class_indices)

#  create CNN model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import InputLayer, Flatten, Dense, Dropout

model = Sequential()

# input layer
model.add(InputLayer(shape = (150, 150, 3))),  

# First Convolution layer
model.add(Conv2D(
    filters=32,
    kernel_size=(3,3),
    activation='relu'    
))

model.add(MaxPooling2D(pool_size=(2,2)))

# Second Convolution layer
model.add(Conv2D(
    filters=64,
    kernel_size=(3,3),
    activation='relu'
))

model.add(MaxPooling2D(pool_size=(2,2)))

# Third Convolution layer
model.add(Conv2D(
    filters=128,
    kernel_size=(3,3),
    activation='relu'
))
model.add(MaxPooling2D(pool_size=(2,2)))


# Flatten
model.add(Flatten())

# Fully Connected Layer
model.add(Dense(512, activation='relu'))

# Dropout
model.add(Dropout(0.5))

# Output Layer
model.add(Dense(1, activation='sigmoid'))

# compile the model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# view architecture
model.summary()

# Train the model
# took 20 min on my laptop with ultra i7 30 GB
history = model.fit(
    train_generator,
    epochs=15,
    validation_data=test_generator
)

# evaluate the model
loss, accuracy = model.evaluate(test_generator)

print("Loss =", loss)
print("Accuracy =", accuracy)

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

# Predict New Image
from tensorflow.keras.preprocessing import image
import numpy as np

# load the image from the folder and convert its size to 150X150
img = image.load_img(
    'E:/deep learning/dog-img.png',
    target_size=(150,150)
)

# convert the image into an array with channels as (150,150,3)
img_array = image.img_to_array(img)

# bring down the image values between 0 and 1
img_array = img_array / 255.0

# add an index axis to the image, it becomes (1, 150, 150, 3)
img_array = np.expand_dims(img_array, axis=0)

# send image array to predict() method
prediction = model.predict(img_array)

# display the predicted probability
print(prediction)  # 0.98

# display whether it is dog or cat
if prediction[0][0] > 0.5:
    print("Dog")
else:
    print("Cat")
