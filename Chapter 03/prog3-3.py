# Program 3.3: A Python program to understand the working of the binary step function.
import tensorflow as tf

# take input values as a tensor
x = tf.constant([-2.0, -1.0, 0.0, 1.0, 2.0])

# Binary step function
# y = 1 if x>=0, else y = 0
y = tf.where(x >= 0, 1.0, 0.0)

print("Input=", x.numpy())
print("Output=", y.numpy())
