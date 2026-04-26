import os
import cv2
import numpy as np

data_path = "Training"

classes = os.listdir(data_path)

IMG_SIZE = 128

data = []
labels = []

print("Preprocessing images...\n")

for cls in classes:
    folder = os.path.join(data_path, cls)

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)

        img = cv2.imread(img_path)

        # Resize image
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Normalize pixel values
        img = img / 255.0

        data.append(img)
        labels.append(classes.index(cls))

data = np.array(data)
labels = np.array(labels)

print("Dataset shape:", data.shape)
print("Labels shape:", labels.shape)
print("\nPreprocessing complete!")
