# Program 2.24: Python program to add a 1D vector to a 2D matrix column-wise by broadcasting.
# broadcasting example
import tensorflow as tf

# 2D tensor
A = tf.constant([[1, 2, 3],
                 [4, 5, 6]])

# 1D tensor (vector)
B = tf.constant([10, 20])

# reshape vector to column shape
B_col = tf.reshape(B, (2,1))  # reshape B to 2 rows and 1 col

# Add tensors. Broadcasting is done in this step
C = A + B_col

print("2D Tensor A:")
print(A)

print("\n1D Tensor B:")
print(B)

print("\nReshaped B (column vector):")
print(B_col)

print("\nResult (A + B_col):")
print(C)

