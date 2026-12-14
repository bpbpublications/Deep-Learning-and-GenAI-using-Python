# Program 13.13: To detect faces in a video using Haar cascade.
# Program for face detection in the video

import cv2

# load haar cascade classifier
# Load face classifier model using CascadeClassifier  from cv2 data
# cv2.data.haarcascades gives path of the haar cascader files
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# capture video from laptop camera
cap = cv2.VideoCapture(0)

# to read from a video file, we can type the filename above 

while 1: # this loop repeats forever unless broken
    ret, frame = cap.read()  # read frame by frame. Return True if read
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # convert color into gray
    faces = face_detector.detectMultiScale(img, 1.3, 5) 
                      # detect faces and return arrays

    # take rectangle coordinates and display in Blue with thickness 2px
    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)       
        
    # cv2.imshow('img',img)  # black and white video
    cv2.imshow('img',frame)  # for color video

    key = cv2.waitKey(30)  # display frame every 30 milliseconds
    if key ==  ord('q'):  # if q is pressed terminate while loop
        break

# release video memory and close all windows   
cap.release()
cv2.destroyAllWindows()





