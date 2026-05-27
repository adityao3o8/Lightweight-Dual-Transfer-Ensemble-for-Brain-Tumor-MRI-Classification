# Minor Brain Tumor Classification

This repository contains a machine learning pipeline for classifying Brain MRI scans into four tumor categories (e.g., glioma, meningioma, no_tumor, pituitary). It includes various Convolutional Neural Network (CNN) implementations, Transfer Learning architectures, and an Ensemble method to maximize accuracy.


## Features

- **Data Preprocessing & Augmentation**: Advanced robust data generation pipelines included in `augmentation.py` and `preprocess.py`.
  
- **Baseline CNN**: A custom neural network constructed in `cnn_model.py` and an enhanced version in `improved_model.py`.
  
- **Transfer Learning**: State-of-the-art pretrained models are fine-tuned for high accuracy.
  - `resnet50.py` - Uses the ResNet50 architecture.
  - `transfer_learning.py` - Uses the EfficientNetB0 architecture.
    
- **Ensemble Evaluation**: `ensemble.py` aggregates predictions from the ResNet50 and EfficientNet models using a weighted prediction strategy.
  
- **Segmentation Visualization**: `segmentation.py` generates tumor-region overlays (and supports loading a trained segmentation model if available).
  
- **Exploration & Tooling**: `explore.py` and `test.py` offer dataset insights.
  

## Setup & Installation

It is recommended to use the generated virtual environment:

```bash
# Activate virtual environment
source venv/bin/activate  # Mac / Linux
# OR
venv\\Scripts\\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```


## Dataset Structure

Place your dataset inside the `Training` and `Testing` folders in the root directory.

```
Testing/
  ├── glioma/
  ├── meningioma/
  ├── no_tumor/
  └── pituitary/
Training/
  ├── glioma/
  ├── meningioma/
  ├── no_tumor/
  └── pituitary/
```


## Running the Application

### 1. Training 
To train individual models from scratch, run any of the training scripts:
```bash
python resnet50.py
python transfer_learning.py  # Builds the efficientnet_model.keras
python improved_model.py
```

### 2. Testing Ensemble
To run weighted predictions across the testing dataset using pre-saved models:
```bash
python ensemble.py
```

### 3. Segmentation Visualization
Run the Streamlit app to view tumor segmentation overlays during inference:
```bash
streamlit run app.py
```
