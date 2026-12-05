"""Data loading, cleaning, outlier detection, and train/test splitting utilities."""

from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"


def load_and_clean_travel_costs(path: Path | None = None) -> pd.DataFrame:
    """Load travel_costs.csv, remove duplicates, impute missing values, and return clean DataFrame."""
    csv_path = path or (DATASET_DIR / "travel_costs.csv")
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates()

    num_cols = ["duration_days", "num_travelers", "planned_budget", "actual_total_cost"]
    cat_cols = ["destination", "season", "travel_style", "transport_mode"]

    for col in num_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in cat_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    return df.reset_index(drop=True)


def load_and_clean_expenses(path: Path | None = None) -> pd.DataFrame:
    """Load expenses.csv, remove duplicates, normalize text, and return clean DataFrame."""
    csv_path = path or (DATASET_DIR / "expenses.csv")
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates()

    if "amount" in df.columns and df["amount"].isna().any():
        df["amount"] = df["amount"].fillna(df["amount"].median())
    if "day_of_trip" in df.columns and df["day_of_trip"].isna().any():
        df["day_of_trip"] = df["day_of_trip"].fillna(1)

    for col in ["destination", "category", "payment_mode"]:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    if "description" in df.columns:
        df["description"] = df["description"].fillna("miscellaneous expense").astype(str).str.strip()
        df["clean_description"] = (
            df["description"]
            .str.lower()
            .str.replace(r"[^a-z0-9\s]", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    return df.reset_index(drop=True)


def identify_iqr_outliers(series: pd.Series, factor: float = 1.5) -> pd.Series:
    """Return a boolean mask where True indicates an IQR outlier."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return (series < lower) | (series > upper)


def prepare_budget_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split travel cost features and target into training and testing sets."""
    feature_cols = [
        "destination",
        "duration_days",
        "num_travelers",
        "season",
        "travel_style",
        "transport_mode",
    ]
    X = df[feature_cols].copy()
    y = df["actual_total_cost"].astype(float).copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
