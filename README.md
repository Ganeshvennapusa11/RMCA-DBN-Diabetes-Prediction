# RMCA-DBN: Residual Multi-Channel Attention-Based Deep Belief Network for Diabetes Prediction

## Overview

This project proposes a novel Residual Multi-Channel Attention Deep Belief Network (RMCA-DBN) for early diabetes prediction using structured clinical healthcare data.

The framework combines:

* Residual Multi-Channel Attention (RMCA)
* Deep Belief Networks (DBN)
* Restricted Boltzmann Machines (RBMs)
* Logistic Regression Classification
* SMOTE-based Class Balancing

The model was evaluated on the Kaggle Diabetes Prediction Dataset containing 100,000 patient records and 8 clinical attributes.

---

## Dataset

Dataset: Kaggle Diabetes Prediction Dataset

Features:

* Gender
* Age
* Hypertension
* Heart Disease
* Smoking History
* BMI
* HbA1c Level
* Blood Glucose Level

Target:

* Diabetes (0/1)

---

## Proposed Architecture

Input Data

↓

Label Encoding

↓

Train/Test Split

↓

SMOTE Balancing

↓

Feature Scaling

↓

Residual Multi-Channel Attention (RMCA)

↓

Deep Belief Network (RBM-128 → RBM-64 → RBM-32)

↓

Logistic Regression

↓

Diabetes Prediction

---

## Results

| Metric      | Value  |
| ----------- | ------ |
| Accuracy    | 96.83% |
| Precision   | 93.40% |
| Recall      | 67.47% |
| F1-Score    | 78.35% |
| Specificity | 99.56% |
| ROC-AUC     | 0.9353 |
| PR-AUC      | 0.7795 |

---

## Technologies

* Python
* TensorFlow
* Keras
* Scikit-Learn
* Pandas
* NumPy
* Matplotlib
* SMOTE

---

## Repository Structure

```text
README.md
diabetes_prediction.ipynb
requirements.txt
images/
results/
```

## Citation

If you use this work, please cite the associated RMCA-DBN diabetes prediction research paper.
