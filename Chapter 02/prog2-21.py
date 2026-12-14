# Program 2.21: Python program to find if a given substring exists in a main string.
# Finding if a substring exists or not in a main string
import tensorflow as tf

# String tensor
text = tf.constant(["TensorFlow is powerful"])

# Substring to search is "Flow"
# Check if "Flow" exists using regex
pattern = ".*Flow.*"  # .* means any characters
exists = tf.strings.regex_full_match(text, pattern)
print("Substring exists:", exists.numpy())

