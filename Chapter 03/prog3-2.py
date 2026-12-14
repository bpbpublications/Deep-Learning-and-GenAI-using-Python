# Program 3.2: Write a Python program to implement the identity activation function.
import tensorflow as tf

# Input tensor
x = tf.constant([-2.0, -1.0, 0.0, 1.0, 2.0])

# Identity function (linear)
y = tf.identity(x)

print("Input=", x.numpy())
print("Output=", y.numpy())
