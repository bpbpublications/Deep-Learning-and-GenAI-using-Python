# Program 3.9: Write a Python program to implement a simple neural network with activation functions.
# creating a simple neural network with activation functions
import numpy as np

# create relu function
def relu(x):
    y = max(0, x)
    return y

# create sigmoid function
def sigmoid(x):
    y = 1 / (1 + np.exp(-x))
    return y

# take input data for the network
input_data = np.array([3,2])

# define all weights for hidden layer and output layer
# a dictionary with nodes and their weights
weights = {'node0': np.array([1,0]),
           'node1': np.array([-1,2]),
           'output': np.array([1,2])}

# calculate the values passed to node0 and node1
node0_value = (input_data * weights['node0']).sum()
node1_value = (input_data * weights['node1']).sum()

# show the nodes in the hidden layer
hidden_layer_values = np.array([node0_value, node1_value])
print("Data in hidden layer= ", hidden_layer_values)

# the above values are passed to relu function
node0_output = relu(node0_value)  # 3
node1_output = relu(node1_value)  # 1

# show the nodes in the hidden layer
hidden_layer_output = np.array([node0_output, node1_output])
print("Data after applying relu= ", hidden_layer_output)

# calculate values passed to output layer
output_node_value = (hidden_layer_output * weights['output']).sum()
print("Data in output layer= ", output_node_value)  # 5

# the above value is passed to sigmoid function
final_output = sigmoid(output_node_value)
print("Final output from the network= ", final_output)  # 1



