# Program 2.12: Program to multiply two matrices.
# to calculate product of two matrices
import tensorflow as tf

# Define two constant matrices
m1 = tf.constant([[1, 2], [3, 4]])
m2 = tf.constant([[5, 6], [7, 8]])

# Perform matrix multiplication
m3 = tf.matmul(m1, m2)  # m3 = m1@m2

# Print the result
print("Product matrix")
print(m3.numpy())  # numpy() will convert tensor into an array



