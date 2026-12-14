# Program 2.8: A Python program to update the variable values in TensorFlow.
# updating variables
import tensorflow as tf

# create a variable and store a group of values
v = tf.Variable([10, 20, 30])
print('Variable= ', v)

# replace the above values with 4,5,6
v.assign([4,5,6])
print('After replacing the elements= ', v)

# now replace only the 2nd value by 99
v[2].assign(99)
print('After replacing 2nd element= ', v)
