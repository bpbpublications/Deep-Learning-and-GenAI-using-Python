# Program 2.19: Python program to split a string into pieces or tokens.
# break a string into pieces
import tensorflow as tf
sentence = tf.constant("Welcome to Deep Learning")
words = tf.strings.split(sentence, sep=" ") # break where a space is found
print(words.numpy())

sentence = tf.constant("Welcome-to-Deep Learning")
words = tf.strings.split(sentence, sep="-") # break where hyphen is found
print(words.numpy())
