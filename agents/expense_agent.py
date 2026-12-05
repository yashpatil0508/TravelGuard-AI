"""Expense categorization and anomaly detection agent."""

from pathlib import Path
import re
from typing import Dict, Any
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CATEGORY_MODEL_PATH = BASE_DIR / "saved_models" / "category_model.joblib"
ANOMALY_MODEL_PATH = BASE_DIR / "saved_models" / "anomaly_model.joblib"


class ExpenseAgent:
    """Categorizes expense descriptions and flags anomalous transactions."""

    def __init__(self):
        self._cat_artifact = None
        self._anom_artifact = None

    def _load_category(self) -> dict:
        if self._cat_artifact is None:
            if not CATEGORY_MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Category model not found at {CATEGORY_MODEL_PATH}. Run models/train_category.py first."
                )
            self._cat_artifact = joblib.load(CATEGORY_MODEL_PATH)
        return self._cat_artifact

    def _load_anomaly(self) -> dict:
        if self._anom_artifact is None:
            if not ANOMALY_MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Anomaly model not found at {ANOMALY_MODEL_PATH}. Run models/train_anomaly.py first."
                )
            self._anom_artifact = joblib.load(ANOMALY_MODEL_PATH)
        return self._anom_artifact

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def categorize_expense(self, description: str) -> Dict[str, Any]:
        artifact = self._load_category()
        model = artifact["model"]
        cleaned = self._clean_text(description)
        pred_category = str(model.predict([cleaned])[0])
        probs = model.predict_proba([cleaned])[0]
        confidence = float(round(max(probs), 3))
        return {
            "description": description,
            "predicted_category": pred_category,
            "confidence": confidence,
        }

    def check_anomaly(
        self,
        amount: float,
        category: str | None = None,
        description: str = "",
        day_of_trip: int = 1,
        payment_mode: str = "UPI",
    ) -> Dict[str, Any]:
        if category is None and description:
            category = self.categorize_expense(description)["predicted_category"]
        category = category or "Food"

        artifact = self._load_anomaly()
        model = artifact["model"]
        stats = artifact.get("category_stats", {})

        row = pd.DataFrame(
            [
                {
                    "amount": float(amount),
                    "day_of_trip": int(day_of_trip),
                    "category": category,
                    "payment_mode": payment_mode,
                }
            ]
        )
        pred = int(model.predict(row)[0])  # -1 = anomaly, 1 = normal
        cat_stat = stats.get(category, {})
        cat_mean = float(cat_stat.get("mean", 1000.0))
        cat_std = float(cat_stat.get("std", 500.0))

        # Combine Isolation Forest signal with z-score guard
        z_score = (amount - cat_mean) / max(cat_std, 1.0)
        is_anomaly = (pred == -1) or (z_score > 2.5)

        if is_anomaly:
            alert = (
                f"Anomaly Alert: ₹{amount:,.0f} in {category} is unusually high "
                f"(typical {category} average is ~₹{cat_mean:,.0f})."
            )
        else:
            alert = f"Expense of ₹{amount:,.0f} in {category} looks normal."

        return {
            "amount": float(amount),
            "category": category,
            "is_anomaly": bool(is_anomaly),
            "z_score": round(float(z_score), 2),
            "category_average": round(cat_mean, 2),
            "alert": alert,
        }
