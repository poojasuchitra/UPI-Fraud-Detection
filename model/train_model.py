"""
train_model.py
--------------
Trains the fraud detection model on the REAL Kaggle Credit Card Fraud dataset.

Dataset: creditcard.csv (from kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 real transactions
- 492 actual fraud cases (0.17%)
- 30 features: Time, V1-V28 (PCA), Amount, Class

Run:
    cd model
    python train_model.py
Output:
    fraud_model.pkl
"""

import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "fraud_model.pkl")

FEATURE_COLUMNS = [
    "Time", "Amount",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28"
]
TARGET = "Class"


def main():
    print("Loading real Kaggle dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"Total records: {len(df)}")
    print(f"Fraud cases: {df[TARGET].sum()} ({df[TARGET].mean()*100:.2f}%)")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples")

    pipeline = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ))
    ])

    print("Training model... please wait...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["Genuine", "Fraud"]))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

    joblib.dump({
        "pipeline": pipeline,
        "feature_columns": FEATURE_COLUMNS
    }, MODEL_PATH)
    print(f"\nModel saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
