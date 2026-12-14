# Program 2.7: Write a Python program to create variables using the TensorFlow library.
# creating variables
import tensorflow as tf
# Creating a variable by storing initial value of 5
v1 = tf.Variable(5.24, name="my_var")  # name is not compulsory
print("v1= ", v1)

# Creating a variable from a list of float numbers
v2 = tf.Variable([1.0, 2.0, 3.0])
print("v2= ", v2)

# Creating a variable by converting constant
cnst = tf.constant([[10, 20], [30, 40]])
v3 = tf.Variable(cnst)
print('v3= ', v3)
