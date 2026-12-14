# Program 4.3: A Python program to understand Gradient Descent to minimize the loss by adjusting the weight and bias.
# Gradient Descent example 
import numpy as np

# Sample data
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 10])  # Perfect linear relation (y = 2x)

# Initialize parameters
w = 0.0
b = 0.0

# Hyperparameters
learning_rate = 0.01
epochs = 1000
n = len(x)

# Gradient Descent
for i in range(epochs):
    y1 = w * x + b
    
    # Compute gradients
    dw = (-2/n) * np.sum(x * (y - y1))
    db = (-2/n) * np.sum(y - y1)
    
    # Update parameters
    w = w - learning_rate * dw
    b = b - learning_rate * db

    # Print progress every 100 epochs
    if i % 100 == 0:
        loss = np.mean((y - y1)**2)
        print('Epoch %d, Loss: %.4f, Weight= %.4f, Bias= %.4f' % (i, loss, w, b))
        
print("\nFinal parameters:")
print('Epoch %d, Loss: %.4f, Weight= %.4f, Bias= %.4f' % (i, loss, w, b))



