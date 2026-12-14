# Program 2.13: To find the transpose of a matrix.
# to find transpose of a matrix
import tensorflow as tf

# Define the original 2x3 matrix
matrix = tf.constant([[1, 2, 3], 
                      [4, 5, 6]])

print("Original Matrix Shape:", matrix.shape) 
print("Original Matrix:\n", matrix.numpy())

# Transpose the matrix using tf.transpose()
transposed_matrix = tf.transpose(matrix)

# Print the result
print("\nTransposed Matrix Shape:", transposed_matrix.shape) 
print("Transposed Matrix:\n", transposed_matrix.numpy())



