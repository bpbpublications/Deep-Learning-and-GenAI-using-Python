# Program 2.20: Extract a substring from a given string.
# extracting a substring from a main string
import tensorflow as tf
text = tf.constant("Hello world Yes!")
# Extract a substring starting at index 6 with a length of 5
substring = tf.strings.substr(text, pos=6, len=5) 
print(substring.numpy())

