# Program 12.5: A Python program to divide text into characters without taking spaces as tokens.
# character tokenization
text = 'The Taj    Mahal'

# list comprehensiion that eliminates spaces.
# take ch from text if it is not a space.
characters = [ch for ch in text if ch != ' ']

# display the list of characters
print(characters)
