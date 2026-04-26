import os
import cv2
import matplotlib.pyplot as plt

data_path = "Training"


classes = os.listdir(data_path)

for cls in classes:
    folder = os.path.join(data_path, cls)
    img_name = os.listdir(folder)[0]
    img_path = os.path.join(folder, img_name)

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.imshow(img)
    plt.title(cls)
    plt.axis('off')
    plt.show()
