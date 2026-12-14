# Program 13.10: Face detection using a Haar cascade pre-trained model.
# Program to detect the faces using Haar cascade
import cv2

# load image
img = cv2.imread("d:/py/images/couple.jpg")

# convert image into gray since haar cascade classifiers are trained 
# on gray images
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Load face classifier model using CascadeClassifier  from cv2 data
# cv2.data.haarcascades gives path of the haar cascader files
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# check if the model is loaded or not
print(face_detector.empty()) # False means loaded

# detect faces and return arrays containing coordinates of the faces.
# scaleFactor -> how much the image size is reduced at each image scale.
# minNeighbors -> how many rectangles should confirm each face to retain it. 
faces = face_detector.detectMultiScale(gray_img, scaleFactor=1.2, minNeighbors=5)

# display rectangle coordinates of detected faces
print(faces)  # [[289 120  98  98]]

# draw rectangle around the faces
# (255, 0,0 ) -> BGR values, 3 -> thickness of line in rectangle
for x,y,w,h in faces:
    img = cv2.rectangle(img, (x,y), (x+w, y+h), (255,0,0), 3)

# display the image till a key is pressed
cv2.imshow("imageface", img)
cv2.waitKey(0)  
cv2.destroyAllWindows() 




