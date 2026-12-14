# Program 13.15: Program for detecting objects in an image or photo.
# object detection in an image
import cv2
from ultralytics import YOLO

# load the pre-trained yolo11n model
model = YOLO("yolo11n.pt")

# Function to perform object detection on an image
def detect_objects(image_path):
    # Load the image
    image = cv2.imread(image_path)
    # Perform object detection
    results = model(image)
    # retrieve boxes, confidences and label ids
    boxes = results[0].boxes.xyxy.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()
    labels = results[0].boxes.cls.cpu().numpy().astype(int)

    # Draw bounding boxes and labels on the image
    for box, conf, label in zip(boxes, confs, labels):
        if conf >= 0.4:  # display name only when confidence is > 40%
            # convert coordinates into integers
            x1, y1, x2, y2 = map(int, box)
            # find out label names by giving label ID
            label_name = model.names[label]
            # draw rectangle around the image
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)                 
            # convert confidence into string and join it with label name
            str1 = label_name+" "+str(conf) 
            # put the text above the box
            cv2.putText(image, str1, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Display the image with boxes and text
    cv2.imshow('Image', image)
    # close all windows when a key is pressed
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
# try with an image in the computer
image_path = 'D:/py/images/transport1.jpg'
detect_objects(image_path)  # call the function
