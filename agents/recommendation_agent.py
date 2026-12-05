"""Personalized travel savings and re-budgeting recommendation agent."""

from typing import Dict, Any, List
from utils.budget_calculator import calculate_dynamic_rebudget


class RecommendationAgent:
    """Generates actionable cost-saving and dynamic re-budgeting advice."""

    CATEGORY_TIPS = {
        "Food": [
            "Mix local eateries/dhabas with sit-down restaurants to cut food spend by 25–35%.",
            "Book stays with complimentary breakfast to save ₹300–₹600/day.",
        ],
        "Hotel": [
            "Consider verified homestays or boutique hostels instead of peak-rate resorts.",
            "Book mid-week check-ins to avoid weekend surge pricing.",
        ],
        "Transport": [
            "Rent a scooter or use metro/local buses instead of private cabs for short hops.",
            "Pre-book intercity trains or off-peak flights to avoid last-minute fare spikes.",
        ],
        "Shopping": [
            "Set a strict souvenir cap (e.g. 5–10% of total budget) and skip airport retail.",
        ],
        "Activities": [
            "Bundle attraction passes or prioritize 1–2 signature paid experiences per trip.",
        ],
    }

    def recommend_for_rebudget(
        self,
        original_budget: float,
        spent_so_far: float,
        total_days: int,
        days_elapsed: int,
        predicted_total_cost: float | None = None,
        highest_spend_category: str = "Food",
    ) -> Dict[str, Any]:
        rebudget = calculate_dynamic_rebudget(
            original_budget=original_budget,
            spent_so_far=spent_so_far,
            total_days=total_days,
            days_elapsed=days_elapsed,
            predicted_total_cost=predicted_total_cost,
        )
        tips: List[str] = list(rebudget["recommendations"])
        tips.extend(self.CATEGORY_TIPS.get(highest_spend_category, self.CATEGORY_TIPS["Food"]))
        rebudget["recommendations"] = tips
        return rebudget
