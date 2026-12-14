# Program 3.6: Write a Python program to implement the ReLU activation function.
import tensorflow as tf

x = tf.constant([-2.0, -1.0, 0.0, 1.0, 2.0])

# ReLU activation
y = tf.nn.relu(x)

print("Input=", x.numpy())
print("Output=", y.numpy())


