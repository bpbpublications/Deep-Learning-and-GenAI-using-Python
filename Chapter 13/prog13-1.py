# Program 13.1: Read and display a grayscale image in OpenCV.
# import OpenCV module 
import cv2 

# read an image as a black and white image
img = cv2.imread('d:/py/images/robo.png', 0)  # 0 indicates gray image

print('Gray image shape= ', img.shape)
print('Height= ', img.shape[0])
print('Width= ', img.shape[1])

# then display it
cv2.imshow("In b&w", img)

# wait 
cv2.waitKey(0)  # wait for pressing a key on keyboard
cv2.destroyAllWindows()  # closes all windows
