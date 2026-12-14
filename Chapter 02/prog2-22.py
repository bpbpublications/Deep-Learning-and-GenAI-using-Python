# Program 2.22: Python program to find the dot product of two tensors.
# Tensor dot product
import tensorflow as tf
# Create two tensors
A = tf.constant([1, 2, 3])
B = tf.constant([4, 5, 6])

# Compute dot product
result = tf.tensordot(A, B, axes=1)

print("Tensor A= ", A.numpy())
print("Tensor B= ", B.numpy())
print("Dot Product= ", result.numpy())


