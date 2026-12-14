# Program 3.5: Write a Python program to implement the TanH activation function.
import tensorflow as tf

x = tf.constant([-2.0, -1.0, 0.0, 1.0, 2.0])

# tanh activation
y = tf.math.tanh(x)

print("Input=", x.numpy())
print("Output=", y.numpy())

