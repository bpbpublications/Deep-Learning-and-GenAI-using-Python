# Program 3.1: Write a Python program to implement a simple neural network.
# creating a simple neural network
import numpy as np

# take input data for the network
input_data = np.array([3, 2])

# define all weights for hidden layer and output layer
# a dictionary with nodes and their weights
weights = {'node0': np.array([1,0]),
           'node1': np.array([-1,2]),
           'output': np.array([1,2])}

# calculate the values passed to node0 and node1
# these are sum of weighted inputs
node0_value = (input_data * weights['node0']).sum()
node1_value = (input_data * weights['node1']).sum()

# show the nodes in the hidden layer
hidden_layer_values = np.array([node0_value, node1_value])
print("Data in hidden layer= ", hidden_layer_values)

# calculate values passed to output layer
# this is sum of weighted inputs for hidden layer
output_data = (hidden_layer_values * weights['output']).sum()

# show final output given by output layer
print("Final output= ", output_data)  # 5
