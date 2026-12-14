# Program 2.23: Python program to add a 1D vector to a 2D matrix row-wise by broadcasting.
# broadcasting example
import tensorflow as tf

# Create a 2D tensor
A = tf.constant([[1, 2, 3],
                 [4, 5, 6]])

# Create a 1D tensor
B = tf.constant([10, 20, 30])

# Add tensors. Here, broadcasting is done
C = A + B

print("2D Tensor A:")
print(A)

print("\n1D Tensor B:")
print(B)

print("\nResult (A + B):")
print(C)


