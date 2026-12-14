# Program 13.3: Display an image till a key is pressed on the keyboard.
# program to display an image till the key 'q' is pressed
import cv2
# read an image
img = cv2.imread('d:/py/images/robo.png', 1)  
while True: # display it forever
    cv2.imshow("A robo image", img)
    key = cv2.waitKey(1) & 0xFF  # wait to receive the ASCII of key pressed
    if key == ord('q'):  # if it is q then break the loop
        break
    
cv2.destroyAllWindows() # closes all windows

