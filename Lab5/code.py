import cv2
import numpy as np
import matplotlib.pyplot as plt
img1 = cv2.imread('Photos/coin.jpg', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('Photos/coinphotorotated.jpg', cv2.IMREAD_GRAYSCALE)
img3 = cv2.imread('Photos/coinrotated90.jpg', cv2.IMREAD_GRAYSCALE)
plt.figure(figsize=(10,4))
plt.subplot(1,3,1), plt.imshow(img1, cmap='gray'), plt.title("Изображение монеты"), plt.axis('off')
plt.subplot(1,3,2), plt.imshow(img3, cmap='gray'), plt.title("Изображение монеты угол 90°"), plt.axis('off')
plt.subplot(1,3,3), plt.imshow(img2, cmap='gray'), plt.title("Фото монеты под углом"), plt.axis('off')
plt.show()
#1. Используйте ORB для нахождения ключевых точек на фотографии монеты.
orb = cv2.ORB_create(nfeatures=1000)
kp1_orb, des1_orb = orb.detectAndCompute(img1, None)
kp2_orb, des2_orb = orb.detectAndCompute(img2, None)
kp3_orb, des3_orb = orb.detectAndCompute(img3, None)
index_params = dict(algorithm=6, table_number=6, key_size=12,
multi_probe_level=1)
search_params = dict(checks=50)
#3. Примените FLANN для поиска совпадений
flann = cv2.FlannBasedMatcher(index_params, search_params)
matches_orb = flann.knnMatch(des1_orb, des2_orb, k=2)
good_orb = []
for m,n in matches_orb:
  if m.distance < 0.75*n.distance:
      good_orb.append(m)
img_orb = cv2.drawMatches(img1, kp1_orb, img2, kp2_orb, good_orb[:20], None,
flags=2)
#2. Сопоставьте фото монеты с её изображением под другим углом.
plt.figure(figsize=(12,6))
plt.imshow(img_orb), plt.title("Совпадения (ORB + FLANN)"), plt.axis('off')
plt.show()
#4. Оцените качество сопоставления при повороте изображения на 90°.
matches_orb = flann.knnMatch(des1_orb, des3_orb, k=2)
good_orb = []
for m,n in matches_orb:
  if m.distance < 0.75*n.distance:
      good_orb.append(m)
img_orb = cv2.drawMatches(img1, kp1_orb, img3, kp3_orb, good_orb[:20], None,
flags=2)
plt.figure(figsize=(12,6))
plt.imshow(img_orb), plt.title("Совпадения (ORB + FLANN)"), plt.axis('off')
plt.show()
# Алгоритм идеально сопоставил ключевые точки при повороте на 90 градусов
#5. Сделайте вывод, насколько устойчив ORB к вращению объектов.
# При поворотах одного изображения ORB всегда будет определять одинаковые ключевые точки.
# Однако если объект лежит под углом и изменяет размер, то алгоритм FLANN начинает выдавать
# неправильные совпадения
