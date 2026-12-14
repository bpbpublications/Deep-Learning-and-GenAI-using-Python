# Program 13.6: Rotating an image by 90 degrees in clockwise direction.
# rotate an image in clock-wise direction by 90 deg
import cv2
import matplotlib.pyplot as plt

# read the image
img = cv2.imread('D:/py/images/model.png')

# Plot the original image, display it in 1st cell in 1X2 grid
plt.subplot(1, 2, 1)
plt.title("Original")
plt.imshow(img)

# rotate it 90 deg clock-wise
rotated_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

#Save the rotated image
cv2.imwrite('d:/py/images/rotated_model.png', rotated_img)

# display the rotated image in 2nd cell in 1X2 grid
plt.subplot(1, 2, 2)
plt.title("Rotated")
plt.imshow(rotated_img)
plt.show() # display both


