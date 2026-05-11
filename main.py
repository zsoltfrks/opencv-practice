import cv2
import numpy as np

#https://www.inf.u-szeged.hu/~tanacs/kepreg/globlis_kszbls_s_vgs.html 

image = cv2.imread("shapes_10.jpg", cv2.IMREAD_COLOR)
#image = cv2.imread("shapes_11.jpg", cv2.IMREAD_COLOR)
#image = cv2.imread("shapes_12.jpg", cv2.IMREAD_COLOR)
#image = cv2.imread("shapes_13.jpg", cv2.IMREAD_COLOR)
#image = cv2.imread("shapes_14.jpg", cv2.IMREAD_COLOR)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Globalis kuszoboles
mask = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 160, 255, cv2.THRESH_BINARY_INV)[1]

contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

selected = np.zeros_like(mask)
result = image.copy()

# Korszeru komponensek megtartasa.
for contour in contours:
	area = cv2.contourArea(contour)
	perimeter = cv2.arcLength(contour, True)
	if perimeter == 0:
		continue

	circularity = 4 * np.pi * area / (perimeter * perimeter)
	if area >= 3000 and circularity >= 0.75:
		cv2.drawContours(selected, [contour], -1, 255, -1)
		cv2.drawContours(result, [contour], -1, (0, 255, 255), 3)

cv2.imwrite("output_szurke.png", gray)
cv2.imwrite("output_szegmentalt.png", mask)
cv2.imwrite("output_kivalasztott.png", selected)
cv2.imwrite("output_eredmeny.png", result)

cv2.imshow("Szurke", gray)
cv2.imshow("Szegmentalt", mask)
cv2.imshow("Komponensek", selected)
cv2.imshow("Eredmeny", result)

cv2.waitKey(0)
cv2.destroyAllWindows()


