import os

data_path = "Training"

classes = os.listdir(data_path)

print("Dataset Overview:\n")

total_images = 0

for cls in classes:
    folder = os.path.join(data_path, cls)
    count = len(os.listdir(folder))
    total_images += count

    print(f"{cls}: {count} images")

print("\nTotal images:", total_images)
import cv2

print("\nSample image sizes:\n")

for cls in classes:
    folder = os.path.join(data_path, cls)
    img_name = os.listdir(folder)[0]
    img_path = os.path.join(folder, img_name)

    img = cv2.imread(img_path)
    print(f"{cls}: {img.shape}")
