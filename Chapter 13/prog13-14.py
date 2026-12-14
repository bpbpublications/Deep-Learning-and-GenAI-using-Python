# Program 13.14: Capture the plate numbers of vehicles from the webcam using Haar cascade.
# Finding and storing vehicle number plate data

import cv2

# Load the Haar cascade for detecting the vehicle number plates 
plateCascade = cv2.CascadeClassifier("D:/DS2025/Project1/haarcascade_russian_plate_number.xml")

# check if loaded correctly
print(plateCascade.empty())  # False means loaded correctly

# start capturing video from webcam / laptop camera
cap = cv2.VideoCapture(0)

# initialize 
imgRoi = None  # region of interest in the image 
count = 0  # number for the image
minArea = 500  # minimum area of the image

# start an infinite loop
while True:
    # read the video frame by frame
    success, img = cap.read()

    if not success:  # come out if frame not read
        break

    # convert frame into grayscale
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # detect number plates in the image
    numberPlates = plateCascade.detectMultiScale(imgGray, scaleFactor=1.2, minNeighbors=4 )

    # retrieve coordinates of the rectangular area from numberPlates
    for (x, y, w, h) in numberPlates:
        area = w * h
        if area > minArea:  # it should be more than 500 px
            # display rectangle on the image
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            # crop the image area and store into imgRoi
            imgRoi = img[y:y+h, x:x+w]
            # displaly the cropped image of the plate
            cv2.imshow("Number Plate", imgRoi)

    # Show the frame every iteration
    cv2.imshow("Result", img)

    # Check keyboard every iteration
    key = cv2.waitKey(1) & 0xFF

    # if 's' is pressed, save the image with the name 0.jpg, 1.jpg, 2.jpg etc. 
    if key == ord('s') and imgRoi is not None:
        # save the image. imwrite() takes image name and the image file
        cv2.imwrite("D:/DS2025/Project1/"+str(count)+".jpg", imgRoi)
        # display that the image is saved
        print("Saved "+str(count)+".jpg")
        # increase the image count
        count += 1
    # if 'q' is pressed, come out of infinite while loop
    elif key == ord('q'):
        break

# after coming out, release video from memory and close all windows
cap.release()
cv2.destroyAllWindows()





