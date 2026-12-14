# Program 2.10: Python program to add two numbers.
# addition of two numbers
import tensorflow as tf

# take input. Both a and b should be int or float
a = tf.constant(10.0, name='a')
b = tf.constant(3.5, name='b')

# add these values using + 
c = a+b
print('Sum of two= ', c)

# add these values using add() function
c = tf.add(a, b, name = 'Sum tensor')
print('Sum of two=', c)


