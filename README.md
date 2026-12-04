# Credit Card Fraud Detection using Machine Learning

An educational end-to-end machine learning project that classifies anonymized credit-card transactions as legitimate or potentially fraudulent.

## Project overview

Fraudulent transactions are rare compared with legitimate transactions. This project explores the problem using Python, Pandas and Scikit-learn, compares two classification algorithms, and evaluates them with metrics that are more informative than accuracy for an imbalanced dataset.

**Important:** This is a learning/demo project. It is not connected to a bank, payment gateway or live card network, and must not be used to approve or decline real transactions.

## Dataset

Download the **Credit Card Fraud Detection** dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Extract `creditcard.csv` into `data/creditcard.csv`.

The commonly used dataset contains 284,807 transactions, including 492 fraud cases (about 0.17%). It has 30 input columns (`Time`, `Amount`, and `V1`–`V28`) and a target column named `Class`. `Class = 1` means fraud and `Class = 0` means legitimate. `V1`–`V28` are anonymized PCA components; their original business meanings are not provided.

The dataset is highly imbalanced. Accuracy alone can be misleading, so this project reports precision, recall, F1-score, average precision (area under the precision-recall curve), ROC-AUC and confusion matrices.

## Tech stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Jupyter Notebook

## Repository structure

```text
credit-card-fraud-detection/
├── data/
│   └── README.md
├── models/
│   └── .gitkeep
├── notebooks/
│   └── credit_card_fraud_detection.ipynb
├── reports/
│   └── figures/
├── src/
│   ├── train.py
│   └── predict.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Download and extract `creditcard.csv` from Kaggle into the `data/` folder.

### 5. Run the notebook

```bash
jupyter notebook
```

Open `notebooks/credit_card_fraud_detection.ipynb` and run the cells from top to bottom.

### 6. Or train from the terminal

From the repository root:

```bash
python src/train.py
```

The script saves the selected model to `models/best_model.joblib`, evaluation metrics to `reports/model_metrics.json`, and plots to `reports/figures/`.

## Machine learning workflow

1. Load and validate the dataset.
2. Inspect data types, missing values and class distribution.
3. Explore transaction amount and feature correlations.
4. Split data into stratified training and test sets.
5. Fit preprocessing only on the training data using Scikit-learn pipelines.
6. Train Logistic Regression and Random Forest with class weighting.
7. Compare model performance on the untouched test split.
8. Select the model with the highest average precision and save it.

The test set is not oversampled. This preserves the natural class distribution during evaluation. Class weighting is used as a baseline approach to address imbalance.

## Evaluation metrics

- **Precision:** Of transactions flagged as fraud, how many were actually fraud?
- **Recall:** Of all fraudulent transactions, how many did the model identify?
- **F1-score:** Harmonic mean of precision and recall.
- **Average precision:** Summarizes the precision-recall curve and is useful for rare positive classes.
- **ROC-AUC:** Measures ranking ability across thresholds.
- **Confusion matrix:** Shows true/false positives and negatives.

No performance score is hard-coded in this README. Run the project on the downloaded dataset to generate results in your environment.

## Limitations and responsible use

- The dataset represents historical European card transactions from September 2013, not current Indian banking transactions.
- PCA features are anonymized, so their original meaning cannot be interpreted.
- A probability threshold of 0.5 is only a baseline and may not be optimal for a real fraud-review process.
- False positives and false negatives have different business costs. Threshold selection should be based on a documented validation process.
- A real deployment would require monitoring, drift detection, privacy controls, security review and human oversight.

## Author

**Kaustubh Rathi**

Student project | Machine Learning | Python

---

If you find this project useful, consider giving the repository a star.
