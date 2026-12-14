# Program 13.4: Reading, resizing, and displaying an image in color.
# import OpenCV module 
import cv2 

# read an image in color
img = cv2.imread('d:/py/images/robo.png', 1)  # 1 indicates color image
print('Color image shape= ', img.shape)

# resize the image to 1/3rd
w = int(img.shape[1]/3)
h = int(img.shape[0]/3)
resized_img = cv2.resize(img, (w, h))
print('Resized image shape= ', resized_img.shape)

# then display it
cv2.imshow("Resized image", resized_img)

# wait 
cv2.waitKey(2000)  # wait for 2 secs
cv2.destroyAllWindows()  # closes all windows

