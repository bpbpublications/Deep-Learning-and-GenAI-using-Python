# Program 2.14: Program to find sum of elements column-wise and row-wise in a tensor.
# to find sums of elements across dimensions of a tensor
import tensorflow as tf

# Create a sample tensor
tensor = tf.constant([[1, 2, 3],
                      [4, 5, 6],
                      [7, 8, 9]])

# Sum of all elements in the tensor
total_sum = tf.reduce_sum(tensor)
print(f"Total sum of all elements: {total_sum.numpy()}")

# Sum along a specific axis (e.g., axis 0 for column-wise sum)
column_sum = tf.reduce_sum(tensor, axis=0)
print(f"Sum along axis 0 (columns): {column_sum.numpy()}")

# Sum along a specific axis (e.g., axis 1 for row-wise sum)
row_sum = tf.reduce_sum(tensor, axis=1)
print(f"Sum along axis 1 (rows): {row_sum.numpy()}")

# Sum along multiple axes
# This sums across column-wise and row-wise, equivalent to total_sum 
# for a 2D tensor
sum_both_axes = tf.reduce_sum(tensor, axis=[0, 1])
print(f"Sum along both axes: {sum_both_axes.numpy()}")


