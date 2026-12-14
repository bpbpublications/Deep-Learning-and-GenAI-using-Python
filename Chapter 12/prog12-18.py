# Program 12.18: Python program to convert audio into text:
# speech to text conversion
import speech_recognition as sr

# create a speech recognizer
r = sr.Recognizer()

while 1:    # infinite loop
    # open the microphone 
    with sr.Microphone() as mic:
        print("Listening... Say exit to terminate")
        # reduce the noise in the background after sampling for 0.2 seconds            
        r.adjust_for_ambient_noise(mic, duration=0.2)
        # take audio from the mic
        audio = r.listen(mic)
        # convert audio to text
        text = r.recognize_google(audio)
        # convert text to lowercase
        text = text.lower()  
        print("You said:", text)
           
        # if exit is found in the text, terminate
        if "exit" in text: 
            print("Exiting program...")
            break  # terminate infinite loop



