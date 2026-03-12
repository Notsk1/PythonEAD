import cv2
import numpy as np

class RingDetection:
    """
    Class for detecting ring from a camera
    """
    def __init__(self) -> None:
        pass

    def color_find_ring(self, current_frame):

        # Convert the frame to HSV color space
        hsv = cv2.cvtColor(current_frame, cv2.COLOR_BGR2HSV)

        # Define the lower and upper bounds for the green color in HSV
        LOWER_GREEN = np.array([35, 100, 100])
        UPPER_GREEN = np.array([85, 255, 255])

        # Threshold the HSV image to get only the green colors
        mask = cv2.inRange(hsv, LOWER_GREEN, UPPER_GREEN)

        # Find contours in the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        centroid = (-1, -1)
        if contours:
            max_area = 0
            largest_contour = None
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > max_area:
                    max_area = area
                    largest_contour = contour

            # Compute the centroid of the largest contour
            if largest_contour is not None:
                moments = cv2.moments(largest_contour)
                if moments['m00'] != 0:
                    centroid = (float(moments['m10'] / moments['m00']),
                                float(moments['m01'] / moments['m00']))

        return centroid