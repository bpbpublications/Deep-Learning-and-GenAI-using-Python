# Program 4.4: A Python program to understand SGD to minimize the loss by adjusting the weight and bias.
# Understanding Stochastic Gradient Descent 
import numpy as np

# Sample data
inputs = np.array([1, 2, 3, 4, 5])
outputs = np.array([2, 4, 6, 8, 10])

# Initialize parameters
w = 0.0
b = 0.0

learning_rate = 0.01
epochs = 160

# Stochastic Gradient Descent
for epoch in range(epochs):
    for i in range(len(inputs)):
        x = inputs[i]
        y = outputs[i]
                
        y1 = w * x + b
        
        # Gradients for single sample
        dw = -2 * x * (y - y1)
        db = -2 * (y - y1)
        
        # Update weight and bias
        w = w - learning_rate * dw
        b = b - learning_rate * db

    # display progress
    loss = np.mean((y - y1)**2)
    print('Epoch %d, Loss: %.4f, Weight= %.4f, Bias= %.4f' % (epoch, loss, w, b))

print("\nFinal parameters:")
print('Epoch %d, Loss: %.4f, Weight= %.4f, Bias= %.4f' % (epoch, loss, w, b))
