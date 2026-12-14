# Program 2.9: Adding or subtracting values from a variable.
# add and subtract values from a variable
import tensorflow as tf

# create a variable and store a group of values
v = tf.Variable([10, 20])
print('Variable= ', v)

# add 4, 5 to the above values
v.assign_add([4,5])
print('After adding values= ', v)

# subtract 5,5 from the above values
v.assign_sub([5,5])
print('After subtracting values= ', v)

