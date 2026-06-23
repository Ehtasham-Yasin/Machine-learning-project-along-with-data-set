# 💳 Mitigating Financial Risk: Fraud Detection in Highly Imbalanced Ledger Systems

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end predictive modeling framework comparing cost-sensitive **Logistic Regression** and a hyperparameter-optimized **Multi-Layer Perceptron (MLP)** neural network to surface credit card fraud in highly skewed datasets.

---

## 📈 Executive Summary & Business Impact

In highly skewed transaction environments, traditional classification models frequently fail by predicting the majority class. This project avoids synthetic data generation artifacts (e.g., SMOTE) in favor of **cost-sensitive machine learning architectures** to detect fraud efficiently under extreme class imbalance.

* **The Problem:** 227,845 total transactions with only 394 fraudulent cases—an extreme **0.1729% fraud rate**.
* **The Solution:** A dual-engine approach offering a choice between an **aggressive safety-net model** (High Recall) and an **efficient automated filter** (High Precision).

---

## 🔬 Data Architecture & Pipeline

### 1. Stratified Holdout Framework
To prevent data leakage and guarantee reliable generalization metrics, the dataset was split into:
* **Training Pool:** 80% (182,276 records) used for cross-validation and hyperparameter tuning.
* **Locked Holdout Slice:** 20% (45,569 records) completely isolated and utilized only for the final verification.

### 2. Preprocessing & Imbalance Management
* **Feature Normalization:** A `StandardScaler` pipeline scales the disparate dimensions of `Time` and `Amount` to match the variance scales of the 28 anonymized PCA components.
* **Class Weighting:** Imbalance is managed natively via cost-sensitive training. The Logistic Regression engine uses mathematically balanced inverse class weights, while the MLP uses a controlled 1:20 minority replication matrix.

---

## ⚙️ Model Architecture & Optimization

### Linear Baseline: Logistic Regression
* Run via a 5-Fold Stratified Cross-Validation loop using an `lbfgs` solver ($C=1.0$).
* **CV Performance:** `0.9776 ± 0.0102` ROC AUC with a blistering execution time of ~1.5 seconds.

### Deep Baseline: Multi-Layer Perceptron (MLP)
A randomized hyperparameter search across network topologies, weight decays ($\alpha$), and optimization learning rates isolated the champion neural network:

| Trial | Hidden Layers | Alpha ($\alpha$) | Learning Rate | Validation AUC | Status |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 00 | `(64, 32)` | 1.8e-04 | 4.1e-03 | 0.9338 | - |
| 01 | `(128,)` | 6.6e-05 | 4.3e-03 | 0.9409 | - |
| 02 | `(32,)` | 2.0e-04 | 4.8e-03 | 0.9315 | - |
| **03** | **`(64,)`** | **3.9e-05** | **4.0e-04** | **0.9548** | **🏆 Chosen Champion** |
| 04 | `(64,)` | 4.3e-05 | 6.9e-03 | 0.9420 | - |
| 05 | `(128,)` | 4.7e-04 | 4.9e-03 | 0.9433 | - |

---

## 📊 Final Evaluation (Holdout Performance)

The final models were refitted against the complete training pool and tested against the entirely unseen 20% holdout split.

| Estimator | Dataset Split | ROC AUC | Average Precision (AP) | F1-Score | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Pool Refit | 0.9877 | 0.7281 | 0.1011 | 0.0535 | 0.9175 |
| **Logistic Regression** | **Holdout (Unseen)** | **0.9777** | **0.7877** | **0.1001** | **0.0529** | **0.9367** |
| **MLP Classifier** | Pool Refit | 1.0000 | 0.9826 | 0.9289 | 0.8873 | 0.9746 |
| **MLP Classifier** | **Holdout (Unseen)** | **0.9556** | **0.8483** | **0.8442** | **0.8667** | **0.8228** |

### 🔍 Diagnostic Deep-Dive

> ⚠️ **The Overfitting Trade-Off:** The MLP neural network exhibits textbook training memorization, capturing a perfect `1.0000` Training ROC AUC. Despite this, it generalizes beautifully to the holdout set, producing an exceptional **Average Precision of 0.8483** and a balanced **F1-score of 0.8442**.

> 📉 **The Precision vs. Recall Tension:** The Logistic Regression engine scores a dominant **ROC AUC (0.9777)** and captures **93.67% of all fraud cases**. However, at a standard `0.5` threshold, its hyper-aggressive fraud-flagging causes Precision to plummet to **0.0529**, generating high volumes of false positives.

---

## 💡 Operational Recommendation

Depending on the operational constraints of the target financial institution, this repository offers two distinct implementation paths:

* **Scenario A (Risk-Averse / Manual Review Fleet Available):** Deploy **Logistic Regression**. It catches **93.67%** of all fraudulent hits, minimizing financial leakage at the expense of a higher manual audit queue.
* **Scenario B (Low Overhead / Automated Workflows):** Deploy the **MLP Classifier**. It yields an exceptionally clean **86.67% Precision** rate, making it perfect for instantaneous, automated account freezes without alienating legitimate users.

---

## 🛠️ Repository Structure
```text
├── data/                  # Stratified train/test splits (git-ignored)
├── notebooks/             # Model training, CV tuning, and evaluation logs
├── requirements.txt       # Software dependencies
└── README.md              # Project documentation