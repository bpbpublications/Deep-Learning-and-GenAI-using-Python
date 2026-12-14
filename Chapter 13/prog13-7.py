# Program 13.7: Blurring an image by applying a Gaussian blur effect.
# Applying Gaussian blur for an image
import cv2
import matplotlib.pyplot as plt

# Load the image
img = cv2.imread('d:/py/images/model.png')

# Plot the original image, display it in 1st cell in 1X2 grid
plt.subplot(1, 2, 1)
plt.title("Original")
plt.imshow(img)

# blur using Gaussian filter
blurred_img = cv2.GaussianBlur(img, (9, 9), 0)

#Save the blurred image
cv2.imwrite('d:/py/images/blurred_model.png', blurred_img)

# Plot the blured image, display it in 2nd cell in 1X2 grid
plt.subplot(1, 2, 2)
plt.title("Gaussian Blur")
plt.imshow(blurred_img)
plt.show()



