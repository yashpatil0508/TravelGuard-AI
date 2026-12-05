"""Train TF-IDF + Logistic Regression for automatic expense categorization."""

import sys
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from utils.preprocessing import load_and_clean_expenses


def train_category_model() -> dict:
    """Train TF-IDF + Logistic Regression classifier on expense descriptions."""
    df = load_and_clean_expenses()
    X = df["clean_description"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=1500)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)

    save_dir = BASE_DIR / "saved_models"
    save_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = save_dir / "category_model.joblib"
    joblib.dump({"model": pipe, "classes": list(pipe.classes_)}, artifact_path)

    print(f"Expense Categorization Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, zero_division=0))
    print(f"Saved category model to {artifact_path}")
    return {"accuracy": round(float(acc), 4), "path": str(artifact_path)}


if __name__ == "__main__":
    train_category_model()
