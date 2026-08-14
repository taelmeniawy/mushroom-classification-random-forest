# 🍄 Mushroom Classification with Random Forest

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-data%20processing-150458?logo=pandas)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-visualization-11557c)](https://matplotlib.org/)

A supervised machine-learning project that classifies mushrooms as **edible or poisonous** using categorical feature encoding and a Random Forest classifier.

## 📌 Project Overview

This project implements the workflow contained in `notebooks/LabProject.ipynb`.

The notebook:

1. Loads `mushrooms.csv` from `/content/mushrooms.csv`.
2. Inspects dataset shape, schema, and class distribution.
3. Visualizes the edible/poisonous class distribution.
4. Encodes the target and categorical features with `LabelEncoder`.
5. Removes `veil-type` when that column exists.
6. Splits the data into training and testing sets using an 80/20 split.
7. Uses stratification and `random_state=42`.
8. Trains a `RandomForestClassifier` with 100 trees.
9. Generates predictions.
10. Prints a classification report.
11. Visualizes the confusion matrix.

## 🎯 Problem Statement

Given categorical mushroom characteristics, predict whether a mushroom belongs to the edible (`e`) or poisonous (`p`) class.

The target column in the notebook is `class`.

## 🛠️ Tech Stack

- **Language:** Python
- **Data manipulation:** pandas
- **Visualization:** Matplotlib, Seaborn
- **Preprocessing:** scikit-learn `LabelEncoder`
- **Model:** `RandomForestClassifier`
- **Evaluation:** Classification report and confusion matrix

## 🔄 Machine Learning Workflow

```text
mushrooms.csv
     │
     ▼
Data Loading & Inspection
     │
     ▼
Class Distribution Visualization
     │
     ▼
Label Encoding
(target + categorical features)
     │
     ▼
Remove veil-type if present
     │
     ▼
80/20 Stratified Train/Test Split
     │
     ▼
Random Forest
100 estimators
     │
     ▼
Predictions
     │
     ├── Classification Report
     └── Confusion Matrix
```

## 🌳 Model Configuration

The notebook uses:

```python
RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
```

The train/test split uses:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

## 📊 Evaluation

The notebook evaluates the classifier with:

- `classification_report`
- `confusion_matrix`

The classification report is generated using the original target class names, while the confusion matrix uses the same class labels.

**No fixed accuracy/F1/precision/recall numbers are claimed in this README because the uploaded notebook contains the evaluation code but not a stored execution output with numerical results.**

## ⚠️ Important Preprocessing Note

The original notebook creates a single `LabelEncoder` instance for the feature columns and repeatedly calls `fit_transform()` for each column.

For faithful reproduction, `src/train_model.py` preserves this behavior.

For a future production deployment, feature encoders should instead be fitted once per feature and persisted as part of a preprocessing pipeline, so the exact training-time mappings can be reused for unseen inference data.

## 🚀 Setup

### 1. Clone

```bash
git clone <your-github-repository-url>
cd mushroom-classification-random-forest
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place `mushrooms.csv` at:

```text
data/raw/mushrooms.csv
```

The script will use that path.

### 5. Run

```bash
python src/train_model.py
```

## 📁 Repository Structure

```text
mushroom-classification-random-forest/
├── data/
│   ├── raw/
│   │   └── mushrooms.csv        # not included
│   └── processed/
├── notebooks/
│   └── LabProject.ipynb
├── src/
│   └── train_model.py
├── .gitignore
├── README.md
└── requirements.txt
```

The dataset is intentionally not included in the repository package.

## 📓 Original Notebook

The original notebook is preserved in:

`notebooks/LabProject.ipynb`

## 📄 Resume Project Summary

- Developed a **Random Forest classification pipeline** to distinguish edible and poisonous mushrooms, including categorical feature encoding, stratified 80/20 train-test splitting, model training, and prediction using scikit-learn.
- Implemented model evaluation with a **classification report and confusion matrix**, supported by exploratory class-distribution visualization using pandas, Matplotlib, and Seaborn.

## 👤 Author

**Taha Ahmed Elmeniawy**
