# Program 3.4: Write a Python program to implement the Logistic activation function.
import tensorflow as tf

x = tf.constant([-2.0, -1.0, 0.0, 1.0, 2.0])

# Sigmoid activation
y = tf.math.sigmoid(x)

print("Input=", x.numpy())
print("Output=", y.numpy())
