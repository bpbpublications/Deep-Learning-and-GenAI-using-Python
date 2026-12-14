# Program 12.17: Python program to translate from English to Hindi: 
! pip install googletrans
# import Translator class and create an object to it
from googletrans import Translator
tr = Translator()

# accept input text
str = input('Enter text: ')
# call translate() method on the text to convert into Hindi
output = await tr.translate(str, dest="hi")
print(output.text)



