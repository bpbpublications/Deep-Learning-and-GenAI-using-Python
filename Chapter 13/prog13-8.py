# Program 13.8: Sharpening an image by applying a sharpening kernel.
# sharpening an image
import cv2
import matplotlib.pyplot as plt
import numpy as np

image = cv2.imread('D:/py/images/eye.png')

# use stronger kernel for sharpening
kernel = np.array([[-1, -1, -1],
                   [-1,  9, -1],
                   [-1, -1, -1]])

# apply the kernel to the image using filter2D()
sharpened = cv2.filter2D(image, -1, kernel)

# display the image
plt.subplot(1,2,1)
plt.title("Original")
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis("off")

# display the sharpened image
plt.subplot(1,2,2)
plt.title("Sharpened")
plt.imshow(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB))
plt.axis("off")

# display both the images
plt.show() 



