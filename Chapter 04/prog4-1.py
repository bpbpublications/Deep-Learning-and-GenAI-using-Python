# Program 4.1: Write a Python program to create a simple neural network and display the error, delta, and learning rate of the network.
# Creating a simple neural network without back propagation 
import numpy as np

# define weights for hidden layer and output layer
w1 = 0.11; w2 = 0.21; w3 = 0.12; w4 = 0.08; w5 = 0.14; w6 = 0.15

# take input data and create input layer
i1=2; i2=3
input_data = np.array([i1, i2])

# learning rate 
a = 0

# define weights for nodes h1 and h2 in hidden layer and output layer
w = {'h1': np.array([w1, w2]),
     'h2': np.array([w3, w4]),
     'output': np.array([w5, w6])}

# expected output from this network is 1
expected = 1

# calculate the values passed to h1 and h2 nodes in hidden layer
h1_value = (input_data * w['h1']).sum()
h2_value = (input_data * w['h2']).sum()

# display the hidden layer
hidden_layer = np.array([h1_value, h2_value])
print('Hidden layer= ', hidden_layer)

# calculate values passed to output layer
output = (hidden_layer * w['output']).sum()

# show final output given by output layer
print('Output= ', output)  

# calculate error
error = (1/2)*(output - expected)**2
print('Error= ', error)

# delta is deviation between the output and expected output
# learning rate is a constant to multiply the derivate of error function
delta = output - expected
print('Delta= ', delta, 'Learning rate= ', a)


