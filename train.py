"""Train and evaluate credit-card fraud detection models."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_curve,
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "creditcard.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"


def load_data(path=DATA_PATH):
    """Load and validate the Kaggle creditcard.csv file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place it in the data/ folder."
        )
    df = pd.read_csv(path)
    if "Class" not in df.columns:
        raise ValueError("Expected target column 'Class' was not found.")
    if df.isnull().any().any():
        print("Warning: missing values found; dropping rows with missing values.")
        df = df.dropna()
    if not set(df["Class"].unique()).issubset({0, 1}):
        raise ValueError("Class must contain only 0 (legitimate) and 1 (fraud).")
    return df


def make_eda_plots(df):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    counts = df["Class"].value_counts().sort_index()
    plt.figure(figsize=(7, 4))
    sns.barplot(x=["Legitimate", "Fraud"], y=[counts.get(0, 0), counts.get(1, 0)])
    plt.title("Transaction class distribution")
    plt.ylabel("Number of transactions")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "class_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4))
    sns.histplot(data=df, x="Amount", hue="Class", bins=60, stat="density",
                 common_norm=False, element="step")
    plt.yscale("log")
    plt.title("Transaction amount distribution (log scale)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "amount_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(12, 9))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0,
                cbar=True, xticklabels=True, yticklabels=True)
    plt.title("Feature correlation heatmap")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()


def build_models():
    # Scaling is fitted on training data only because it is inside the pipeline.
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1500, class_weight="balanced", solver="liblinear",
                random_state=42
            ))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=250, max_depth=None, min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=-1,
                random_state=42
            ))
        ])
    }


def evaluate_model(name, model, X_test, y_test):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "model": name,
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "average_precision": average_precision_score(y_test, probabilities),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "predictions": predictions,
        "probabilities": probabilities,
    }


def save_evaluation_plots(y_test, results):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for result in results:
        name = result["model"]
        cm = confusion_matrix(y_test, result["predictions"])
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Legitimate", "Fraud"],
                    yticklabels=["Legitimate", "Fraud"])
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"Confusion matrix - {name}")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        plt.savefig(FIGURE_DIR / f"{safe_name}_confusion_matrix.png", dpi=160)
        plt.close()

        precision, recall, _ = precision_recall_curve(y_test, result["probabilities"])
        plt.figure(figsize=(6, 4))
        plt.plot(recall, precision, label=f"AP = {result['average_precision']:.4f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Precision-recall curve - {name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / f"{safe_name}_precision_recall.png", dpi=160)
        plt.close()


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print("\nClass counts:\n", df["Class"].value_counts())
    print(f"\nFraud rate: {df['Class'].mean() * 100:.4f}%")

    make_eda_plots(df)
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    results = []
    fitted_models = {}
    for name, model in build_models().items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        result = evaluate_model(name, model, X_test, y_test)
        results.append(result)
        fitted_models[name] = model
        print(f"\n{name}")
        print(classification_report(
            y_test, result["predictions"],
            target_names=["Legitimate", "Fraud"], zero_division=0
        ))

    # Select by average precision (area under the precision-recall curve).
    best = max(results, key=lambda item: item["average_precision"])
    best_model = fitted_models[best["model"]]
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")

    summary = [{
        key: float(result[key]) if key != "model" else result[key]
        for key in ["model", "precision", "recall", "f1_score",
                    "average_precision", "roc_auc"]
    } for result in results]
    with open(REPORT_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_evaluation_plots(y_test, results)
    print("\nModel comparison:")
    print(pd.DataFrame(summary).sort_values("average_precision", ascending=False))
    print(f"\nBest model by average precision: {best['model']}")
    print(f"Saved model to: {MODEL_DIR / 'best_model.joblib'}")
    print(f"Saved reports and plots to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
