"""Train and compare Linear Regression, Random Forest, and Gradient Boosting for trip budget prediction."""

import sys
from pathlib import Path
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from utils.preprocessing import load_and_clean_travel_costs, prepare_budget_train_test


def train_budget_models() -> dict:
    """Train candidate regressors, select the best one, and save it with joblib."""
    df = load_and_clean_travel_costs()
    X_train, X_test, y_train, y_test = prepare_budget_train_test(df)

    cat_features = ["destination", "season", "travel_style", "transport_mode"]
    num_features = ["duration_days", "num_travelers"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=200, random_state=42),
    }

    results = {}
    best_name = None
    best_pipeline = None
    best_r2 = -np.inf

    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = r2_score(y_test, preds)
        results[name] = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}

        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_pipeline = pipe

    save_dir = BASE_DIR / "saved_models"
    save_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = save_dir / "budget_model.joblib"
    joblib.dump(
        {
            "model": best_pipeline,
            "best_model_name": best_name,
            "metrics": results,
            "feature_columns": num_features + cat_features,
        },
        artifact_path,
    )

    print("Budget Model Comparison:")
    for name, m in results.items():
        print(f"  {name}: MAE=₹{m['MAE']}, RMSE=₹{m['RMSE']}, R2={m['R2']}")
    print(f"Selected best model: {best_name} -> saved to {artifact_path}")
    return {"best_model": best_name, "metrics": results, "path": str(artifact_path)}


if __name__ == "__main__":
    train_budget_models()
