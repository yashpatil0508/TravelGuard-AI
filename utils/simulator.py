"""What-if and travel disruption cost simulation utilities."""

from typing import Dict, Any


DISRUPTION_SCENARIOS = {
    "Extra Day Stay": {
        "description": "Extend trip by 1 additional day (accommodation + meals + local transport).",
        "multiplier_type": "extra_days",
    },
    "Flight Delay / Rebooking": {
        "description": "Airline rebooking fee, extra meal, and airport transfer.",
        "fixed_cost": 4500.0,
    },
    "Weather / Roadblock Detour": {
        "description": "Alternate cab/route and 1-night emergency stay.",
        "fixed_cost": 3200.0,
    },
    "Peak Season Hotel Surge": {
        "description": "20% surge on remaining accommodation & local bookings.",
        "pct_increase": 0.20,
    },
    "Minor Medical / Pharmacy": {
        "description": "Clinic consultation and travel medicine contingency.",
        "fixed_cost": 1800.0,
    },
}


def simulate_extra_days(
    base_estimated_cost: float,
    base_days: int,
    extra_days: int = 1,
    planned_budget: float | None = None,
) -> Dict[str, Any]:
    """Simulate extending a trip by N extra days."""
    base_days = max(int(base_days), 1)
    extra_days = max(int(extra_days), 1)
    # Intercity transit is already paid; marginal daily cost is ~65% of average daily total
    marginal_daily_cost = round((base_estimated_cost / base_days) * 0.65, -1)
    additional_expense = round(marginal_daily_cost * extra_days, 2)
    revised_total = round(base_estimated_cost + additional_expense, 2)

    budget_gap = None
    advice = "Your revised trip fits within your planned budget."
    if planned_budget is not None:
        budget_gap = round(planned_budget - revised_total, 2)
        if budget_gap < 0:
            advice = (
                f"Consider increasing your budget by ₹{abs(budget_gap):,.0f} "
                "or reducing optional activities and dining upgrades."
            )

    return {
        "extra_days": extra_days,
        "additional_expense": additional_expense,
        "revised_total": revised_total,
        "planned_budget": planned_budget,
        "budget_gap": budget_gap,
        "advice": advice,
    }


def simulate_disruption(
    scenario_name: str,
    base_estimated_cost: float,
    base_days: int,
    planned_budget: float | None = None,
) -> Dict[str, Any]:
    """Simulate a named travel disruption scenario and return revised cost impact."""
    if scenario_name == "Extra Day Stay":
        sim = simulate_extra_days(base_estimated_cost, base_days, extra_days=1, planned_budget=planned_budget)
        return {
            "scenario": scenario_name,
            "description": DISRUPTION_SCENARIOS[scenario_name]["description"],
            "impact_cost": sim["additional_expense"],
            "revised_total": sim["revised_total"],
            "budget_gap": sim["budget_gap"],
            "advice": sim["advice"],
        }

    cfg = DISRUPTION_SCENARIOS.get(scenario_name, {"description": "Custom disruption", "fixed_cost": 2500.0})
    if "fixed_cost" in cfg:
        impact = float(cfg["fixed_cost"])
    else:
        impact = round(base_estimated_cost * float(cfg.get("pct_increase", 0.15)), 2)

    revised_total = round(base_estimated_cost + impact, 2)
    budget_gap = round(planned_budget - revised_total, 2) if planned_budget is not None else None
    advice = (
        f"Maintain a contingency buffer of at least ₹{impact:,.0f} for {scenario_name.lower()}."
    )
    if budget_gap is not None and budget_gap < 0:
        advice += f" Revised total exceeds budget by ₹{abs(budget_gap):,.0f}."

    return {
        "scenario": scenario_name,
        "description": cfg["description"],
        "impact_cost": impact,
        "revised_total": revised_total,
        "budget_gap": budget_gap,
        "advice": advice,
    }
