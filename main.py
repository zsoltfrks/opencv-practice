import cv2
import numpy as np

# 1. Szurkearnvalatos beolvasas
img_gray = cv2.imread("car_numberplate_dirty_01.png", cv2.IMREAD_GRAYSCALE)

# 2. Medianszures
img_median = cv2.medianBlur(img_gray, 21)

# 3. Kuszoboles
_, img_thresh = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY_INV)

# 4. Morfologiai szures
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
img_morph = cv2.morphologyEx(img_thresh, cv2.MORPH_OPEN, kernel, iterations=1)

# 5. Abszolut kulonbseg
img_diff = cv2.absdiff(img_morph, img_thresh)

# 6. Eredmenykep 
img_result = img_gray.copy()
mask = img_diff > 0
img_result[mask] = img_median[mask]

cv2.imshow("img_gray", img_gray)
cv2.imshow("img_median", img_median)
cv2.imshow("img_thresh", img_thresh)
cv2.imshow("img_morph", img_morph)
cv2.imshow("img_diff", img_diff)
cv2.imshow("img_result", img_result)

cv2.waitKey(0)
cv2.destroyAllWindows()


