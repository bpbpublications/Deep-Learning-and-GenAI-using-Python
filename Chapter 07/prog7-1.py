# Program 7.1: Creating a deep neural network to solve the regression problem of predicting house prices in California.
# read data from California housing prices dataset and store into 
# Bunch object
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing()

# find out the feature names (inputs) 
print(housing.feature_names)

# find the target name (output) 
print(housing.target_names)

# find the no. of rows and cols in the dataset
print(housing.data.shape)

# view the first 5 rows of the data, its a 2D array
print(housing.data[:5])

# view first 5 rows of the target, its a 1D array
print(housing.target[:5])

# convert Bunch object into a data frame. Take features and target separately
import pandas as pd
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.Series(housing.target)

# split the data into 80% train and 20% test data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# convert the data using standard scaler
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

# the scaler trains on X_train data and then converts it
X_train = scaler.fit_transform(X_train) 

# the scaler uses its training and converts the X_test
X_test = scaler.transform(X_test)

# build a neural network model in a sequential manner
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense

model = Sequential([
    Input(shape= (X_train.shape[1],)),  # input layer
    Dense(32, activation='relu'), 
    Dense(16, activation='relu'),
    Dense(1) # output layer 
])

# configure the model
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']   # acts like "accuracy" for regression
)

# train the model. It returns history object that contains training 
# information loss, accuracy across each epoch
history = model.fit(
    X_train, y_train,
    epochs=50,
    validation_split=0.2,
    batch_size=32
)

# find out loss during testing 
# evaluate() is for knowing the performance of the neural network 
# loss and mae values should be as less as possible
loss, mae = model.evaluate(X_test, y_test)

print("Test Loss (MSE):", loss)
print("Test MAE:", mae)

# display losses during training and validation 
import matplotlib.pyplot as plt
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.title('Training vs Validation Loss')
plt.legend()
plt.show()

# display losses during training in terms of MAE (Mean Absolute Error)
plt.plot(history.history['mae'], label='Training MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.xlabel('Epochs')

plt.ylabel('MAE')
plt.title('Training vs Validation MAE')
plt.legend()
plt.show()

# predict the price of house based on given input data
values = {'MedInc':3.2031,'HouseAge':52,'AveRooms':5.47761,'AveBedrms':1.0796,'Population':910,'AveOccup':2.26368,'Latitude':37.85,'Longitude':-122.26}
df = pd.DataFrame([values])

# apply standard scaler
# scaler already got trained. Hence, only transform. 
X_test = scaler.transform(df)  

# predict the house price
y_pred = model.predict(X_test)
print("Predicted house price =", y_pred)
