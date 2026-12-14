# Program 13.2: Reading and displaying an image in color using OpenCV.
# import OpenCV module 
import cv2 

# read an image in color
img = cv2.imread('d:/py/images/robo.png', 1)  # 1 indicates color image

print('Color image shape= ', img.shape)
print('Height= ', img.shape[0])
print('Width= ', img.shape[1])
print('Color channels= ', img.shape[2])

# then display it 
cv2.imshow("In color", img)

# wait 
cv2.waitKey(0)  # wait for pressing a key on keyboard
cv2.destroyAllWindows()  # closes all windows
