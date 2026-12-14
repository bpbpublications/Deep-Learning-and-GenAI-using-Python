# Program 3.8: Write a Python program to understand the output of the softmax activation function.
import tensorflow as tf

# Input vector (logits)
x = tf.constant([2.0, 1.0, 0.1])

# Softmax activation
y = tf.nn.softmax(x)

print("Input=", x.numpy())
print("Output=", y.numpy())



