import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score

# ------------------------
# LOAD MODELS
# ------------------------
efficientnet = load_model("efficientnet_model.keras")
resnet = load_model("resnet50_model.keras")

# ------------------------
# DATA
# ------------------------
IMG_SIZE = 224
BATCH_SIZE = 32

test_path = "Testing"

datagen = ImageDataGenerator(rescale=1./255)

test_gen = datagen.flow_from_directory(
    test_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# ------------------------
# GET PREDICTIONS
# ------------------------
eff_preds = efficientnet.predict(test_gen)
res_preds = resnet.predict(test_gen)

# ------------------------
# WEIGHTED ENSEMBLE
# ------------------------
alpha = 0.6  # weight for EfficientNet
beta = 0.4   # weight for ResNet

ensemble_preds = (alpha * eff_preds) + (beta * res_preds)

final_predictions = np.argmax(ensemble_preds, axis=1)
true_labels = test_gen.classes

accuracy = accuracy_score(true_labels, final_predictions)

print("\nEnsemble Accuracy:", accuracy * 100, "%")