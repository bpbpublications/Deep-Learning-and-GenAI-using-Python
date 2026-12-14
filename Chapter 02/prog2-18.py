# Program 2.18: To concatenate some strings and make them a single string.
# Concatenation or Joining the strings
import tensorflow as tf
str1 = tf.constant("Hello")
str2 = tf.constant("World")
str3 = tf.constant("It's me")
result = tf.strings.join([str1, str2, str3], separator=" ")
result = result.numpy() # convert tensor into array
print(result)




