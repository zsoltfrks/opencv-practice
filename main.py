import cv2
import numpy as np

# 1. Szurkearnvalatos beolvasas
img_gray = cv2.imread("car_numberplate_dirty_01.png", cv2.IMREAD_GRAYSCALE)

# 2. Medianszures (nagy szomszédsággal a helyi eltérések eltávolításához)
img_median = cv2.medianBlur(img_gray, 21)

# 3. Küszöbölés az eredeti szürkeárnyalatos képen:
_, img_thresh = cv2.threshold(img_gray, 80, 255, cv2.THRESH_BINARY_INV)

# 4. Morfológiai szűrés: kis objektumok eltávolítása (opening = erode + dilate)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
img_morph = cv2.morphologyEx(img_thresh, cv2.MORPH_OPEN, kernel, iterations=2)

# 5. Abszolút különbség: morfológiai kép és küszöbölt kép között
img_diff = cv2.absdiff(img_morph, img_thresh)

# 6. Eredménykép összeállítása
img_result = img_gray.copy()
# Ahol a különbség > 0, ott a mediánszűrt értékeket használjuk
mask = img_diff > 0
img_result[mask] = img_median[mask]

# Megjelenítés külön ablakokban
cv2.imshow("1. Szurkearnvalatos", img_gray)
cv2.imshow("2. Medianszurt", img_median)
cv2.imshow("3. Kuszoboelt", img_thresh)
cv2.imshow("4. Morfologiai szures", img_morph)
cv2.imshow("5. Abszolut kulonbseg", img_diff)
cv2.imshow("6. Eredmenykep", img_result)

cv2.waitKey(0)
cv2.destroyAllWindows()
