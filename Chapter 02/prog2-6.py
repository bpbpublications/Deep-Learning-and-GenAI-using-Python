# Program 2.6: A Python program to create 3D type of tensors.
# creating tensors with 3D values
import tensorflow as tf
# create a 3D tensor with only one 1D of elements
t1 = tf.constant([[[1,2,3,4,5]]])
print(t1)

# create a 3D tensor with only one 2D of elements
t2 = tf.constant([[[1,2],
                   [3,4],
                   [4,5],
                   [6,7]]])
print(t2)

# create a 3D tensor with only two 2Ds of elements
t3 = tf.constant( [[[1,2],
                   [3,4]],  
                   [[4,5],
                   [6,7]]], dtype= tf.int16)
print(t3)
