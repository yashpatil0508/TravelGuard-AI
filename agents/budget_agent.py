"""Budget prediction agent wrapping the trained regression pipeline."""

from pathlib import Path
from typing import Dict, Any
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "saved_models" / "budget_model.joblib"


class BudgetAgent:
    """Predicts total trip cost and evaluates budget sufficiency."""

    def __init__(self, model_path: Path | None = None):
        self.model_path = model_path or MODEL_PATH
        self._artifact = None

    def _load(self) -> dict:
        if self._artifact is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Budget model not found at {self.model_path}. Run models/train_budget.py first."
                )
            self._artifact = joblib.load(self.model_path)
        return self._artifact

    def predict_trip_cost(
        self,
        destination: str = "Goa",
        duration_days: int = 5,
        num_travelers: int = 1,
        season: str = "Shoulder",
        travel_style: str = "Standard",
        transport_mode: str = "Flight",
        planned_budget: float | None = None,
    ) -> Dict[str, Any]:
        artifact = self._load()
        model = artifact["model"]

        input_df = pd.DataFrame(
            [
                {
                    "destination": destination.title(),
                    "duration_days": int(duration_days),
                    "num_travelers": int(num_travelers),
                    "season": season,
                    "travel_style": travel_style,
                    "transport_mode": transport_mode,
                }
            ]
        )
        predicted = float(round(model.predict(input_df)[0], -1))
        remaining = round(planned_budget - predicted, 2) if planned_budget is not None else None
        sufficient = remaining >= 0 if remaining is not None else None

        return {
            "destination": destination.title(),
            "duration_days": int(duration_days),
            "num_travelers": int(num_travelers),
            "season": season,
            "travel_style": travel_style,
            "transport_mode": transport_mode,
            "estimated_cost": predicted,
            "planned_budget": planned_budget,
            "remaining_budget": remaining,
            "is_sufficient": sufficient,
            "model_used": artifact.get("best_model_name", "Regressor"),
        }
