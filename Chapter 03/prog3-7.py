# Program 3.7: Write a Python program to implement the leaky ReLU activation function.
import tensorflow as tf

x = tf.constant([-3.0, -1.0, 0.0, 1.0, 3.0])

# Leaky ReLU with alpha = 0.01
y = tf.nn.leaky_relu(x, alpha=0.01)

print("Input=", x.numpy())
print("Output=", y.numpy())



