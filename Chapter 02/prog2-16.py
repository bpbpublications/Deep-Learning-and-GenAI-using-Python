# Program 2.16: To read string type of input from keyboard.
# to accept strng type input from keyboard
import tensorflow as tf

# Read input from keyboard
str = input("Please enter a string: ")

# Create a TensorFlow tensor
input_tensor = tf.constant(str, dtype=tf.string)

print(f"You entered: {str}")
print(f"TensorFlow tensor created: {input_tensor}")
print(f"Tensor data type: {input_tensor.dtype}")



