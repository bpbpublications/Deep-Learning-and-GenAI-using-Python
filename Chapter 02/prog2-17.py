# Program 2.17: A Python program using TensorFlow to find the length of a string.
# finding length of a string
import tensorflow as tf
# take string type tensor
text = tf.constant(["Hello", "world!"])
# find its length
len = tf.strings.length(text) 
print("No. of characters in the strings: ", len.numpy())




