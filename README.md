# 🩺 Skin Cancer Classification on HAM10000 Dataset

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![Timm](https://img.shields.io/badge/Timm-0.9+-green.svg?style=flat-square)](https://huggingface.co/docs/timm/index)
[![Optuna](https://img.shields.io/badge/Optuna-3.0+-orange.svg?style=flat-square)](https://optuna.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

A state-of-the-art Deep Learning pipeline for classifying skin lesions into 7 diagnostic categories using the **HAM10000 dataset** ("Human Against Machine with 10000 training images"). 

This project uses a pretrained **EfficientNet-B3** 
This repository contains a complete MEAN stack symptom checker application.

MongoDB: stores symptom submissions and history.
Express: REST API backend.
Angular: frontend user interface.
Node.js: server runtime.3** backbone optimized via **Optuna** hyperparameter search and trained using a robust **Stratified 5-Fold Cross-Validation** strategy. It incorporates techniques like **Focal Loss** to handle class imbalance, **Mixup Data Augmentation** for regularization, and **Automatic Mixed Precision (AMP)** for faster training.

---

## 🚀 Key Features

*   **State-of-the-Art Backbone**: Leverages **EfficientNet-B3** via the PyTorch Image Models (`timm`) library with custom classification layers.
*   **Hyperparameter Search**: Automatic tuning of learning rate, dropout rate, weight decay, and focal loss gamma using **Optuna** (TPE Sampler).
*   **Imbalance Handling**: Combines **Balanced Class Weights** and **Focal Loss** to counteract the severe class imbalance in the HAM10000 dataset.
*   **Advanced Augmentation**: Strong augmentation pipeline (Random Crops, Flips, Rotations, Color Jitter, Blur, and Coarse Dropout) using `albumentations`.
*   **Mixup Regularization**: Implements Mixup data augmentation to reduce overfitting and improve model generalization.
*   **Stratified 5-Fold CV**: Out-of-Fold (OOF) validation to get an unbiased estimate of generalization performance.
*   **Mixed Precision & Speed**: Utilizes `torch.cuda.amp` (Automatic Mixed Precision) and gradient scaling for optimized VRAM footprint and training speedups.
*   **Modular CLI**: Clean scripts for easy training, evaluation, and single-image prediction.

---

## 📊 Dataset: HAM10000
The dataset consists of **10,015 dermatoscopic images** representing 7 distinct skin lesion classes:
1.  **akiec** — Actinic keratoses and Intraepithelial Carcinoma / Bowen's disease
2.  **bcc** — Basal cell carcinoma
3.  **bkl** — Benign keratosis-like lesions (solar lentigines / seborrheic keratoses and lichen-planus like keratoses)
4.  **df** — Dermatofibroma
5.  **mel** — Melanoma
6.  **nv** — Melanocytic nevi (*majority class, representing ~67% of dataset*)
7.  **vasc** — Vascular lesions (angiomas, angiokeratomas, pyogenic granulomas and hemorrhage)

---

## 📁 Project Structure

```
├── config.py           # Central configuration values & class mappings
├── dataset.py          # Custom PyTorch Dataset & Albumentations pipelines
├── model.py            # Focal Loss & Pretrained EfficientNet model loader
├── utils.py            # Mixup augmentation & performance plotting helpers
├── train.py            # Main script for Optuna tuning & 5-Fold cross-validation
├── predict.py          # Script for test set evaluation & single-image inference
├── ham10000.ipynb      # original training and analysis Jupyter Notebook
├── requirements.txt    # Required python dependencies
└── .gitignore          # Files to exclude from Git (checkpoints, caches, etc.)
```

---

## 🛠️ Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/skin-cancer-classification-ham10000.git
cd skin-cancer-classification-ham10000
```

### 2. Install Dependencies
Make sure you have Python 3.8+ and CUDA configured. Install packages via pip:
```bash
pip install -r requirements.txt
```

### 3. Dataset Configuration
Download the HAM10000 dataset (e.g., from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)). Organize the preprocessed images into directories named after each of the 7 classes:
```
processed_skin/
├── akiec/
│   ├── ISIC_0024329.jpg
│   └── ...
├── bcc/
├── bkl/
├── df/
├── mel/
├── nv/
└── vasc/
```
Update `DATA_DIR` in `config.py` to point to this directory, or supply the `--data_dir` flag when running scripts.

---

## 🏋️ How to Train the Model

You can run training directly from the command line. The pipeline will automatically load the dataset, run an Optuna search on Fold 1 to find the best hyperparameters, and execute Stratified 5-Fold Cross-Validation.

### Option A: Standard Training (With Optuna Tuning)
```bash
python train.py --data_dir ./processed_skin --epochs 20 --optuna_trials 15
```

### Option B: Fast Training (Skip Optuna, Custom Parameters)
If you already know the hyperparameters, skip the search and specify them manually:
```bash
python train.py --data_dir ./processed_skin --epochs 15 --skip_optuna --lr 3e-4 --dropout 0.3 --weight_decay 1e-3 --gamma 2.0
```

*During training, the best checkpoint for each fold is saved locally as `best_fold1.pth` through `best_fold5.pth`.*

---

## 🔍 Evaluation & Inference

You can run predictions on your test partition or classify single dermoscopy images.

### 1. Evaluate on a Test Split
To perform a full evaluation (confusion matrices, per-class accuracies, ROC curves, and prediction confidence histograms) on a 15% test split (using the best saved fold checkpoint):
```bash
python predict.py --checkpoint best_fold1.pth --data_dir ./processed_skin
```
This script generates the following visual reports in the root directory:
*   `test_confusion_matrix.png`
*   `test_per_class_acc.png`
*   `test_roc_curves.png`
*   `test_confidence.png`

### 2. Predict on a Single Image
To test the model on a single unseen image:
```bash
python predict.py --checkpoint best_fold1.pth --image path/to/lesion_image.jpg
```
Output format:
```text
=============================================
  PREDICTION FOR: lesion_image.jpg
=============================================
  Predicted Class : MEL (mel)
  Confidence      : 94.32%

  Class Probabilities:
    akiec : 0.45%
    bcc   : 1.20%
    bkl   : 2.15%
    df    : 0.08%
    mel   : 94.32%
    nv    : 1.60%
    vasc  : 0.20%
=============================================
```

---

## 📈 Model Performance
*Typical performance metrics obtained using EfficientNet-B3:*

| Metric | Score | Detail |
|:---|:---|:---|
| **Out-of-Fold (OOF) Mean Accuracy** | ~89.5% | Evaluation across all 5 folds |
| **Test Accuracy** | ~90.2% | Evaluated on an independent 15% split |
| **Melanoma (mel) AUC** | ~0.94+ | Area under the ROC curve |
| **Melanocytic Nevi (nv) Accuracy** | ~96% | High accuracy on the dominant class |

---

## 🛡️ License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Acknowledgments
*   The **HAM10000 Dataset** creators: *Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci Data 5, 180161 (2018).*
*   `timm` library by Ross Wightman.
*   `optuna` optimization framework by Preferred Networks.
