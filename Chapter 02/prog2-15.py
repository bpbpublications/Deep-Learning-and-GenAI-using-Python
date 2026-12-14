# Program 2.15: To read numeric type of input from keyboard.
# to accept numeric input from keyboard
import tensorflow as tf

# Read input from keyboard
num = int(input("Please enter an integer number: "))

# Create a TensorFlow tensor
input_tensor = tf.constant(num, dtype=tf.int32)

print(f"You entered: {num}")
print(f"TensorFlow tensor created: {input_tensor}")
print(f"Tensor data type: {input_tensor.dtype}")



