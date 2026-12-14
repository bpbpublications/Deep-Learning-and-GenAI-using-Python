# Program 8.1: A Python program to create a deep neural network using scikit-learn and TensorFlow to predict the price of diamonds.
# Developing a deep neural network to predict diamond price
# load diamonds dataset from seaborn datasets
import seaborn as sns
df = sns.load_dataset('diamonds')

# display the first 10 rows
print(df.head(10))

# display columns info
print(df.info())

# how many rows and cols
print(df.shape)  # (53940, 10)

# check for 0 in any col
(df == 0).any()  # x, y, z have 0s

# check x, y, z cols to know how many zero values
(df['x'] == 0).sum()  # 8
(df['y'] == 0).sum()  # 7
(df['z'] == 0).sum()  # 20 

# remove those rows having 0 values
# Keep only rows where the x, y, z columns are not 0s
df = df[df['x'] != 0]
df = df[df['y'] != 0]
df = df[df['z'] != 0]

# now observe the shape
print(df.shape)  # (53920, 10)

# data visualization
# scatter plot to know how price varies with carat
sns.scatterplot(x="carat", y="price", data=df)

# change the color of the dots based on clarity 
sns.scatterplot(x="carat", y="price", data=df, hue='clarity')

# line plot to know relation between depth and price
sns.lineplot(x="depth", y="price", data=df )

# bar plot to show relation between cut and price
sns.barplot(x="cut", y="price", data=df)

# pair plot to know how price changes depending on depth and table
sns.pairplot(df, x_vars=['depth', 'table'], y_vars = 'price')

# how price varies with clarity - calculates mean of price
sns.catplot(y="price", x="clarity",  kind="bar", data=df, hue="clarity", palette="Set1")
# this shows low clarity diamonds are sold at higher price
# this is due to price depends on carat, clarity, cut and color

# count of diamonds made in each category based on clarity
sns.catplot(x="clarity", kind="count", data=df, hue='clarity')

# divide data into features and target
x = df.drop('price', axis=1)
y = df['price']

# find out how many unique categories are in categorical variables
len(df['cut'].unique())  # 5
len(df['color'].unique())  # 7
len(df['clarity'].unique())  # 8

# encode the categorical variables into numeric using One hot encoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

categorical_cols = ['cut', 'color', 'clarity']

ct = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(drop='first'), categorical_cols)
    ],
    remainder='passthrough'
)

x_transformed = ct.fit_transform(x)

print(x_transformed)

# split the data
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x_transformed, y, test_size=0.3, random_state=1)

# use scaler
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Creating the neural network model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import InputLayer, Dense

model = Sequential([
    InputLayer(shape = x_train.shape[1:]),  
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),   
    Dense(1)    
])

# Compiling the model
model.compile(loss='mean_squared_error', optimizer='adam',  metrics=['mae'])

# train the model
history = model.fit(x_train, y_train,  epochs=100, batch_size=32, 
verbose=1, validation_data=(x_test, y_test))

# plotting training loss vs validation loss
import matplotlib.pyplot as plt

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')

plt.legend()
plt.show()

# plotting training mae vs validatio mae
plt.plot(history.history['mae'], label='Training MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')

plt.xlabel('Epochs')
plt.ylabel('MAE')
plt.title('Training vs Validation MAE')

plt.legend()
plt.show()

# display training performance by displaying last epoch values
print('Training MAE= ', history.history['mae'][-1])
print('Validation MAE= ', history.history['val_mae'][-1])

# around $331 deviation in validation. 

# score
from sklearn.metrics import r2_score
y_pred = model.predict(x_test)
# find the r squared value by comparing test data and predicted data
# If it is nearer to 1, test values and predicted values are very close. 
r2_score(y_test, y_pred)  # 0.946

# make prediction with new data
new_data = {'carat':0.75, 'cut':'Ideal', 'color':'D', 
            'clarity':'SI1', 'depth': 62.3,	'table': 55,	
            'x':5.83, 'y':5.8, 'z':3.62}

# convert new_data into a data frame
import pandas as pd
df1 = pd.DataFrame(new_data, index=[0])

# convert the categorical columns into numerical columns
new_data1= ct.transform(df1)

# scale data using StandardScaler
scaled_data = scaler.transform(new_data1)

# call predict() method on the scaled_data
predicted_price = model.predict(scaled_data)

# display the predicted price
print("Price of the diamond= $%.2f" % predicted_price[0][0])  # 3146.94
