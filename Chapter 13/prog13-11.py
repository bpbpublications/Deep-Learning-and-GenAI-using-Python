# Program 13.11: OpenCV program to convert a video into black and white.
# Open video from laptop and display it in B&W
import cv2

# Use 0 for webcam, or 'path/to/video.mp4' for a file
cap = cv2.VideoCapture(0)

# Check if the video/webcam opened correctly
if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

while True:  # this is infinite loop that repeats forever
    # Read frame by frame. ret is a boolean, frame is the image array.
    ret, frame = cap.read()
    
    # Break the loop if the video ends or cannot be read
    if not ret:
        break
        
    # Perform any processing here (e.g., converting to grayscale)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Display the resulting frame
    cv2.imshow('Video Playback', gray_frame)
    
    key = cv2.waitKey(30)  # display frame every 30 millisecond 
                           # (approx. 30 frames/sec)
    if key ==  ord('q'):   # if q is pressed terminate while loop
        break
    
# Always release resources and close windows when finished
cap.release()  # remove video from memory
cv2.destroyAllWindows()  




