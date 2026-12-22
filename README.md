# 🩺 BioFusion-AI

### A Multi-Modal Breast Cancer Detection System

> **Read first.** This is a student project, not a medical device. The clinical history used for
> training is synthetic, and each mammogram was paired with an ultrasound image of another patient
> by its position in a folder. The reported scores therefore do not show how the system would
> perform on real patients. In the saved model, the synthetic clinical features carry 55% of the
> feature importance.

## Run the web app

Python 3.12 is recommended. The saved models only load with scikit-learn 1.6.0.

```bash
pip install -r webapp/requirements.txt
cd webapp
export DJANGO_DEBUG=1          # Windows: set DJANGO_DEBUG=1
python manage.py migrate
python manage.py runserver
```

Both images are required. Outside debug mode, set `DJANGO_SECRET_KEY` and `DJANGO_ALLOWED_HOSTS`.

Tests: `python manage.py test prediction` in `webapp/`.

## 🎯 Overview

**BioFusion-AI** is a state-of-the-art hybrid artificial intelligence system that revolutionizes breast cancer diagnosis by intelligently fusing multiple data modalities: mammograms, ultrasound images, and structured clinical history. By combining visual and non-visual data in a unified pipeline, our system delivers enhanced diagnostic accuracy and reliability to support clinical decision-making.

> **Why BioFusion-AI?** Traditional imaging-only approaches can miss subtle cases. Our multi-modal fusion approach leverages the complete patient picture to assist radiologists in making faster, more confident diagnoses—especially valuable in resource-constrained healthcare environments.

---

## 🔬 Motivation

Mammography and ultrasound remain the gold standard for breast cancer screening, yet imaging alone often proves insufficient for definitive diagnosis in complex or ambiguous cases. Current diagnostic workflows face several challenges:

- **Limited Context**: Images lack patient history and risk factors
- **Inter-observer Variability**: Radiologist interpretations can vary
- **Resource Constraints**: Many regions lack specialized diagnostic expertise
- **Time Pressure**: High patient volumes demand faster, accurate assessments

**BioFusion-AI addresses these gaps** by incorporating structured clinical features—breast density, family history, hormone therapy, age, and other risk factors—into the diagnostic pipeline. The result is a smart, data-driven tool designed to augment clinical expertise and improve patient outcomes.

---

## 🏗️ System Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Mammogram     │     │   Ultrasound    │     │ Clinical History│
│     Images      │     │     Images      │     │      Data       │
└────────┬────────┘     └────────┬────────┘     └────────┬────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  MobileNetV2    │     │  MobileNetV2    │     │   Feature       │
│  Fine-tuned CNN │     │  Fine-tuned CNN │     │  Engineering    │
└────────┬────────┘     └────────┬────────┘     └────────┬────────┘
         │                       │                       │
         └───────────────────────┴───────────────────────┘
                                 │
                                 ▼
                         ┌───────────────┐
                         │ Feature Fusion│
                         │  PCA + Scaling│
                         └───────┬───────┘
                                 │
                                 ▼
                         ┌───────────────┐
                         │   Classifier  │
                         │   Ensemble    │
                         └───────┬───────┘
                                 │
                                 ▼
                         ┌───────────────┐
                         │  Prediction   │
                         │ Benign/Malig. │
                         └───────────────┘
```

---

## 🧠 Core Components

### 1. **Image Feature Extraction**
- **Architecture**: Fine-tuned MobileNetV2 convolutional neural networks
- **Modalities**: Separate models for mammogram and ultrasound images
- **Output**: High-dimensional feature vectors capturing visual patterns

### 2. **Synthetic Clinical History**
- **Purpose**: Simulate real-world patient medical records
- **Features**: Breast density, family history, hormone therapy, age, BMI, genetic markers, lifestyle factors
- **Data Types**: Mixed categorical and numerical variables

### 3. **Feature Fusion Pipeline**
- **Preprocessing**: PCA dimensionality reduction and standard scaling
- **Integration**: Concatenation of image features and clinical data
- **Output**: Unified feature vector representing complete patient profile

### 4. **Classifier Ensemble**
Evaluated multiple machine learning algorithms:
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- XGBoost
- **Gradient Boosting** ⭐ (Best performer: 92% accuracy)
- Neural Network variants

### 5. **Data Augmentation**
- Rotation, flipping, zoom, and brightness adjustments
- Improves model generalization and robustness
- Reduces overfitting on limited training data

### 6. **Model Validation**
- Train-test split strategy with stratified sampling
- Cross-validation for robust performance estimates
- Sanity checks with label shuffling to verify learning integrity

---

## 📊 Performance Metrics

| Metric | Score |
|--------|-------|
| **Accuracy** | **91.25%** |
| **Precision** | 90.24% |
| **Recall** | 92.50% |
| **F1-Score** | 91.35% |


### Sanity Check Results ✅
When labels were randomly shuffled, model accuracy dropped to ~50% (random chance), confirming that the model learned meaningful patterns rather than spurious correlations.

---
