# Program 2.5: Creating string type tensors.
# creating strings
import tensorflow as tf
s1 = tf.constant("Hello")
print(s1)

# mention the datatype as tf.string
s2 = tf.constant("Hello", dtype=tf.string)
print(s2)

# a vector with strings 
s3 = tf.constant(["Hyderabad", "Pune", "Mumbai"], dtype=tf.string)
print(s3)




