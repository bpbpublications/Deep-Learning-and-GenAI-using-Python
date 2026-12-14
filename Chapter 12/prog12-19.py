# Program 12.19: Python program to convert text into audio.
# text to speech conversion
from gtts import gTTS

# accept the text input from keyboard
mytext = input("Enter text for audio: ")

# create an object to gTTS library 
myobj = gTTS(text=mytext, lang='en', slow=False)

# save the audio file in d:/py
myobj.save("d:/py/myaudio.mp3")

print('Audio file created...')




