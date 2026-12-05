"""Train Isolation Forest for expense anomaly detection."""

import sys
from pathlib import Path
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from utils.preprocessing import load_and_clean_expenses


def train_anomaly_model() -> dict:
    """Fit IsolationForest on historical expenses and save artifact with joblib."""
    df = load_and_clean_expenses()
    features = ["amount", "day_of_trip", "category", "payment_mode"]
    X = df[features].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["amount", "day_of_trip"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["category", "payment_mode"]),
        ]
    )

    contamination = max(0.03, min(0.15, float(df["is_anomaly"].mean())))
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("detector", IsolationForest(n_estimators=150, contamination=contamination, random_state=42)),
    ])
    pipe.fit(X)

    # IsolationForest outputs -1 for anomaly, 1 for normal
    raw_preds = pipe.predict(X)
    pred_anomalies = (raw_preds == -1).astype(int)

    category_stats = (
        df.groupby("category")["amount"]
        .agg(["mean", "std", "median"])
        .fillna(0.0)
        .to_dict(orient="index")
    )

    save_dir = BASE_DIR / "saved_models"
    save_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = save_dir / "anomaly_model.joblib"
    joblib.dump(
        {
            "model": pipe,
            "feature_columns": features,
            "category_stats": category_stats,
        },
        artifact_path,
    )

    print("Anomaly Detection Evaluation (Isolation Forest):")
    print(classification_report(df["is_anomaly"], pred_anomalies, zero_division=0))
    print(f"Saved anomaly model to {artifact_path}")
    return {"path": str(artifact_path), "detected_anomalies": int(pred_anomalies.sum())}


if __name__ == "__main__":
    train_anomaly_model()
