# Program 13.16: Program for detecting objects in a video.
# object detection in a video
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

# Function to perform object detection on a video
def detect_objects(video_path):
    win_name = "Fullscreen Video"

    # Create a named window and force it into fullscreen mode
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # Load the video
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        # Perform object detection
        results = model(frame)
        # retrieve boxes, confidences and label IDs of the images
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        labels = results[0].boxes.cls.cpu().numpy().astype(int)

        # Draw bounding boxes and labels on the frame
        for box, conf, label in zip(boxes, confs, labels):
            # display box and name only when confidence>40%
            if conf >= 0.4:  
                # convert box coordinates into integer
                x1, y1, x2, y2 = map(int, box)
                # find out label names by giving label ID
                label_name = model.names[label]
                # draw rectangle around the image
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                # convert confidence into string and join it with label name
                str1 = label_name+" "+str(conf) 
                # put the text above the box in white color
                cv2.putText(frame, str1, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3)

        # Display the frame resized to the screen size
        cv2.imshow(win_name, frame)
        # terminate the video when q button pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # release memory of the video and close windows
    cap.release()
    cv2.destroyAllWindows()

# take a sample video
video_path = 'D:/py/images/sample-video.mp4'
detect_objects(video_path)
