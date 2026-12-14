# Program 4.2: Write a Python program to create a simple neural network. Use the back propagation technique to make the network predict the output accurately.
# Same neural network with back propagation 
import numpy as np

# define weights for hidden layer and output layer
w1 = 0.11; w2 = 0.21; w3 = 0.12; w4 = 0.08; w5 = 0.14; w6 = 0.15

# take input data and create input layer
i1=2; i2=3
input_data = np.array([i1, i2])

# learning rate is initally 0
a = 0

# repeat the following steps for 10 times
for i in range(10): 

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
    # learning rate a is a constant to multiply the derivate of    
    # error function
    delta = output - expected
    
    print('Delta= ', delta, 'Learning rate= ', a)
    print('----------------------------------------------')  
    
    # increase the learning rate
    a+=0.05
    
    # updated weights
    w6 = w6 - a*(h2_value*delta)
    w5 = w5 - a*(h1_value*delta)
    w4 = w4 - a*(i2*delta*w6)
    w3 = w3 - a*(i1*delta*w6)
    w2 = w2 - a*(i2*delta*w5)
    w1 = w1 - a*(i1*delta*w5)    
        
    # terminate the loop when the output is closer to 1
    if output>0.9 and output<1.2: break



