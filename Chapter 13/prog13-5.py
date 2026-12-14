# Program 13.5: Storing an image using OpenCV.
# storing an image
import cv2 

# read an image in color
img = cv2.imread('d:/py/images/robo.png', 1)  # 1 indicates color image

# resize the image to 1/3rd
w = int(img.shape[1]/3)
h = int(img.shape[0]/3)
resized_img = cv2.resize(img, (w, h))

# save the resized image on hard disk as .jpg
cv2.imwrite('d:/py/images/robo-resized.jpg', resized_img)


