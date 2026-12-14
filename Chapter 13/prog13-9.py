# Program 13.9: Write a program using OpenCV to draw the contours on a given image.
# Program for contour detection
import cv2
 
# load the image – couple.jpg or shapes.jpg
img = cv2.imread('d:/py/images/shapes.jpg')

# convert into gray image
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 

# to detect edges, we are using edge detection algorithm developed by John F. Canny. 
# 30 to 200 pixel range threshold at the contour will detect the contour.   
edged_img = cv2.Canny(gray_img, 30, 200) 

# find contours in the edged image. Hierarchy -> tree of contours.
# RETR_TREE -> returns tree, CHAIN_APPROX_SIMPLE -> returns only necessary contours
contours, hierarchy = cv2.findContours(edged_img,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)

# display contours in the original image, -1 for total image. (0,255,0) -> Green, 2 px width of line
cv2.drawContours(img,contours,-1,(0,255,0),2)

# show the image with contours drawn on it
cv2.imshow("Image with contours", img)

# close the window when a key is pressed
cv2.waitKey(0)  
cv2.destroyAllWindows()  



