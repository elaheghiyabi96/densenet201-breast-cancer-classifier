# densenet201-breast-cancer-classifier
Transfer learning with DenseNet201 for binary classification of breast cancer histopathology images using BreakHis dataset. Advanced augmentation + class weights. Accuracy: 90.48%.

# 🧬 BreakHis Breast Cancer Classification - DenseNet201

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-orange.svg)
![Keras](https://img.shields.io/badge/Keras-2.10+-red.svg)
![Accuracy](https://img.shields.io/badge/Accuracy-90.48%25-brightgreen.svg)
![Model](https://img.shields.io/badge/Model-DenseNet201-9cf.svg)
![Dataset](https://img.shields.io/badge/Dataset-BreakHis-9cf.svg)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Supported-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

**Advanced DenseNet201 Model for Breast Cancer Binary Classification (Benign vs Malignant)**

</div>

---

## 📌 Overview

This project implements a **state-of-the-art DenseNet201 model** for binary classification of breast cancer histopathology images using the **BreakHis** dataset. The model achieves **90.48% test accuracy** with advanced data augmentation and transfer learning, matching ensemble performance with a single efficient model.

---

## 🎯 Key Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **90.48%** |
| **Best Validation Accuracy** | 90.03% |
| **Benign Precision** | 0.82 |
| **Benign Recall** | 0.89 |
| **Malignant Precision** | 0.95 |
| **Malignant Recall** | 0.91 |
| **F1-Score (Weighted)** | 0.91 |

---

## 📊 Performance Comparison

| Model | Accuracy | Parameters | Size |
|-------|----------|------------|------|
| **DenseNet201** | **90.48%** | 19.4M | 74 MB |
| Ensemble (3 Models) | 90.99% | 28M+ | 110+ MB |
| CNN Baseline | 88.24% | 9.8M | 37 MB |

---

## 📊 Dataset Overview

The **BreakHis** (Breast Cancer Histopathological Images) dataset consists of microscopic images of breast tumor tissues.

| Feature | Description |
|---------|-------------|
| Total Images | 7,909 |
| Classes | Benign (2,480) / Malignant (5,429) |
| Magnifications | 40X, 100X, 200X, 400X |
| Image Size | 224 × 224 × 3 (RGB) |
| Format | PNG / JPG / JPEG |

### Class Distribution

```
Benign    ████████████████░░░░░░░░░░░░░░░░  2,480 (31.4%)
Malignant ████████████████████████████████  5,429 (68.6%)
```

> **Note:** The dataset is imbalanced (Malignant = 69%, Benign = 31%). Class weights were applied to address this.

---

## 🧠 Model Architecture

### DenseNet201 Architecture

```python
# DenseNet201 with Transfer Learning
base_model = DenseNet201(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])
```

### Layer Details

```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ densenet201 (Functional)        │ (None, 7, 7, 1920)     │    18,321,984 │
│ global_average_pooling2d        │ (None, 1920)           │             0 │
│ batch_normalization             │ (None, 1920)           │         7,680 │
│ dense (Dense)                   │ (None, 512)            │       983,552 │
│ dropout (Dropout)               │ (None, 512)            │             0 │
│ dense_1 (Dense)                 │ (None, 256)            │       131,328 │
│ dropout_1 (Dropout)             │ (None, 256)            │             0 │
│ dense_2 (Dense)                 │ (None, 1)              │           257 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
```

**Total Parameters:** 19,444,801 (74.18 MB)  
**Trainable Parameters:** 1,118,977 (4.27 MB)  
**Non-trainable Parameters:** 18,325,824 (69.91 MB)

---

## 🔧 Implementation Details

### Advanced Data Augmentation

```python
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=50,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.25,
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.6, 1.4],
    channel_shift_range=20,
    fill_mode='reflect'
)
```

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Batch Size | 32 |
| Train/Val/Test Split | 70% / 15% / 15% |
| Optimizer | Adam |
| Learning Rate | 1e-4 (with ReduceLROnPlateau) |
| Loss Function | Binary Cross-Entropy |
| Class Weights | Balanced (Benign: 1.59, Malignant: 0.73) |
| Epochs | 50 (Early Stopping at 47) |

### Callbacks

```python
callbacks = [
    EarlyStopping(patience=10, restore_best_weights=True),
    ReduceLROnPlateau(factor=0.3, patience=4, min_lr=1e-7),
    ModelCheckpoint('densenet201_best.keras', save_best_only=True)
]
```

---

## 📈 Results

### Final Classification Report

```
              precision    recall  f1-score   support
      Benign       0.82      0.89      0.85       372
   Malignant       0.95      0.91      0.93       815

    accuracy                           0.90      1187
   macro avg       0.88      0.90      0.89      1187
weighted avg       0.91      0.90      0.91      1187
```

### Confusion Matrix

```
[[331  41]   ← Benign: 331 correct, 41 misclassified
 [ 72 743]]  ← Malignant: 743 correct, 72 misclassified
```

### Training Progress

| Epoch | Train Accuracy | Val Accuracy | Val Loss |
|-------|---------------|--------------|----------|
| 1 | 68.27% | 81.50% | 0.457 |
| 7 | 81.31% | 87.50% | 0.313 |
| 13 | 83.84% | 88.51% | 0.297 |
| 21 | 84.04% | 89.61% | 0.273 |
| 37 | 85.42% | **90.03%** | **0.261** |
| 47 | 85.49% | 90.03% | 0.265 |

---

## 🚀 How to Run

### Step 1: Setup Google Colab

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Step 2: Dataset Preparation

Place your dataset zip file in Google Drive:

```
/content/drive/MyDrive/dataset_cancer_v1.zip
```

Expected folder structure:

```
dataset_cancer_v1/
└── classificacao_binaria/
    ├── 40X/
    │   ├── benign/
    │   └── malignant/
    ├── 100X/
    │   ├── benign/
    │   └── malignant/
    ├── 200X/
    │   ├── benign/
    │   └── malignant/
    └── 400X/
        ├── benign/
        └── malignant/
```

### Step 3: Run the Code

Execute all cells in the Colab notebook. The code will:

- Extract the dataset automatically
- Apply advanced data augmentation
- Train DenseNet201 with transfer learning
- Generate evaluation metrics
- Plot training history
- Save the best model

### Step 4: Outputs

After training, you'll receive:

- Classification Report
- Confusion Matrix
- Training/Validation Curves
- Saved Model (.keras)
- Test Accuracy: 90.48%

---

## 🛠️ Requirements

```bash
pip install tensorflow numpy pandas scikit-learn matplotlib
```

### Dependencies

```
tensorflow>=2.10.0
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
```

---

## 📁 Repository Structure

```
breakhis-breast-cancer-densenet201/
│
├── README.md
├── requirements.txt
├── densenet201_breast_cancer.py
├── densenet201_breast_cancer.ipynb
├── densenet201_best.keras
├── densenet201_final.keras
└── .gitignore
```

---

## 💡 How to Use the Trained Model

```python
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load model
model = tf.keras.models.load_model('densenet201_best.keras')

# Load and preprocess image
img = image.load_img('sample.jpg', target_size=(224, 224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)[0][0]
result = "Malignant" if prediction > 0.5 else "Benign"
print(f"Prediction: {result} (confidence: {prediction:.2f})")
```

---

## 🔍 Interpretation of Results

| What It Means | Details |
|---------------|---------|
| High Precision (Malignant 95%) | Low false positive rate |
| High Recall (Benign 89%) | Excellent at identifying Benign cases |
| High Recall (Malignant 91%) | Rarely misses true Malignant cases |
| Consistent F1-Score (0.91) | Balanced performance across both classes |

---

## 🎓 Lessons Learned

### What Worked

- DenseNet201 with transfer learning performed excellent
- Advanced augmentation improved generalization
- Class weights effectively addressed imbalance
- Early stopping prevented overfitting
- BatchNormalization stabilized training

### Comparison with Ensemble

| Aspect | DenseNet201 | Ensemble |
|--------|-------------|----------|
| Accuracy | 90.48% | 90.99% |
| Model Count | 1 | 3 |
| Size | 74 MB | 110+ MB |
| Inference Speed | Fast | Slow |
| Memory Usage | Low | High |

---

## ⚠️ Limitations

- No Patient-Level Split – Currently uses image-level split
- No Cross-Validation – Only single train/val/test split
- Limited Data – More images could improve robustness
- No Fine-Tuning – DenseNet201 layers are frozen

---

## 🚀 Future Improvements

| Priority | Improvement | Expected Impact |
|----------|-------------|-----------------|
| 1 | Fine-Tuning DenseNet201 | +1-2% accuracy |
| 2 | Patient-wise Cross-Validation | More reliable evaluation |
| 3 | Test Time Augmentation (TTA) | +1% accuracy |
| 4 | Ensemble with DenseNet201 | +1-2% accuracy |
| 5 | Multiclass Classification | 8 tumor subtypes |

---

## 📚 Dataset Citation

```bibtex
@article{breakhis2016,
  title={BreakHis: A Dataset for Breast Cancer Histopathological Image Classification},
  author={Spanhol, F.A. and Oliveira, L.S. and Petitjean, C. and Heutte, L.},
  journal={IEEE Transactions on Biomedical Engineering},
  year={2016}
}
```

---

## 🌐 Dataset Source

[https://data.mendeley.com/datasets/jxwvdwhpc2/1](https://data.mendeley.com/datasets/jxwvdwhpc2/1)

---

## 🔑 Keywords

```
Breast Cancer, Histopathology, Binary Classification, DenseNet201, Transfer Learning,
Deep Learning, BreakHis Dataset, Medical Imaging, Benign vs Malignant,
CNN, TensorFlow, Keras, Image Classification, Computational Pathology
```

---

## 📝 License

This project is licensed under the MIT License.

---

<div align="center">

**⭐ If this project helped you, don't forget to star it! ⭐**

</div>
