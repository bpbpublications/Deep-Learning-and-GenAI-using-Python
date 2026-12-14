# Program 2.11: Let us write another program to calculate the square root value of a given number.
# to find square root of a number
import tensorflow as tf

# take input. It can be int or float
a = tf.constant(25.0)

# find square root using power operator
res = a**0.5 # a rise to the power of 1/2
print('Square root= ', res)

# find square root using sqrt() function
res = tf.sqrt(a)
print('Square root= ', res)


