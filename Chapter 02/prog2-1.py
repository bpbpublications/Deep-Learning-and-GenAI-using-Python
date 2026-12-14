# Program 2.1: Write a Python program to create a scalar.
# creating a scalar
import tensorflow as tf
# pass a constant value to constant() function
c1 = tf.constant(10)
print("Scalar Constant= ", c1)

# pass a constant value along with datatype like tf.int16 or tf.int32
c2 = tf.constant(10, dtype=tf.int16)
print("Scalar Constant= ", c2)


