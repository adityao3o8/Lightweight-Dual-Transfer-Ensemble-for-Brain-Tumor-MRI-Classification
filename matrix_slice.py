import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

# Configuration
TEST_PATH = "Testing"
IMG_SIZE = 224
BATCH_SIZE = 32

def main():
    parser = argparse.ArgumentParser(description="Evaluate a model and plot a confusion matrix.")
    parser.add_argument("--model", type=str, default="resnet50_model.keras", help="Model file to evaluate")
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    try:
        model = load_model(args.model)
    except Exception as e:
        print(f"Failed to load model {args.model}. Ensure the file exists.")
        return

    datagen = ImageDataGenerator(rescale=1./255)
    test_gen = datagen.flow_from_directory(
        TEST_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    if test_gen.samples == 0:
        print("No test images found.")
        return

    print("Generating predictions...")
    preds = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes
    class_labels = list(test_gen.class_indices.keys())

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_labels))

    print("Plotting Confusion Matrix...")
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels, yticklabels=class_labels)
    plt.title(f'Confusion Matrix ({args.model})')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("Saved confusion_matrix.png")
    plt.show()

if __name__ == "__main__":
    main()
