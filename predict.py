"""Predict whether one transaction is potentially fraudulent."""
from pathlib import Path
import argparse
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"


def main():
    parser = argparse.ArgumentParser(description="Credit card fraud prediction")
    parser.add_argument("--amount", type=float, required=True, help="Transaction amount")
    parser.add_argument("--time", type=float, required=True, help="Time feature from dataset")
    parser.add_argument("--features", type=str, default=None,
                        help="Optional CSV containing exactly one row of model features")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold between 0 and 1 (default: 0.5)")
    args = parser.parse_args()

    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run: python src/train.py")

    model = joblib.load(MODEL_PATH)
    if args.features:
        row = pd.read_csv(args.features)
        if len(row) != 1:
            raise ValueError("The features CSV must contain exactly one row.")
        X = row
    else:
        raise SystemExit(
            "The dataset uses anonymized V1–V28 features. Provide a one-row "
            "CSV with all model input columns using --features. The --amount "
            "and --time flags are retained as quick reference but cannot replace "
            "the anonymized feature values."
        )

    probability = float(model.predict_proba(X)[:, 1][0])
    label = "POTENTIALLY FRAUDULENT" if probability >= args.threshold else "LIKELY LEGITIMATE"
    print(f"Prediction: {label}")
    print(f"Estimated fraud probability: {probability:.2%}")
    print("This is an educational model output, not a bank authorization decision.")


if __name__ == "__main__":
    main()
