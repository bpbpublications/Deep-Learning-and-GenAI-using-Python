# Program 13.12: Convert the video file into black and white and save it.
# Open a video file and convert it into B&W and store
import cv2

cap = cv2.VideoCapture("d:/py/images/river.mp4")

# Extract properties from the source video to match requirements
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) # frame width
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) # frame height
fps = cap.get(cv2.CAP_PROP_FPS)  # frames per sec

# Define the codec and create VideoWriter object
codec_info= cv2.VideoWriter_fourcc(*'mp4v')  # specify the codec
out = cv2.VideoWriter('d:/py/images/river_BW.mp4v', codec_info, fps, (frame_width, frame_height))

while True:  # loop forever
    ret, frame = cap.read()  # read a frame
    
    # convert the video frame into grayscale
    processed_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Write the processed frame to the new file
    out.write(processed_frame)

    # Display the converted gray frame
    cv2.imshow('Gray video frame', processed_frame)
    key = cv2.waitKey(30)  # wait for 30 milliseconds before 
                           # displaying next frame                          
    if key ==  ord('q'):   # if q is pressed terminate while loop
        break

# Clean up everything
cap.release()  # release video from memory
out.release()  # release the output video from memory
cv2.destroyAllWindows()  # close all windows




