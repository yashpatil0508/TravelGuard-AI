"""Dynamic re-budgeting, expense tracking, and group settlement calculations."""

from typing import Dict, List, Any


def calculate_dynamic_rebudget(
    original_budget: float,
    spent_so_far: float,
    total_days: int,
    days_elapsed: int,
    predicted_total_cost: float | None = None,
) -> Dict[str, Any]:
    """Compute remaining budget, projected total spend, and actionable adjustment advice."""
    total_days = max(int(total_days), 1)
    days_elapsed = max(0, min(int(days_elapsed), total_days))
    remaining_days = max(total_days - days_elapsed, 0)
    remaining_budget = round(original_budget - spent_so_far, 2)

    if days_elapsed > 0:
        current_daily_burn = spent_so_far / days_elapsed
    elif predicted_total_cost is not None:
        current_daily_burn = predicted_total_cost / total_days
    else:
        current_daily_burn = original_budget / total_days

    if predicted_total_cost is not None and days_elapsed == 0:
        projected_upcoming = predicted_total_cost
    elif predicted_total_cost is not None:
        model_daily = predicted_total_cost / total_days
        blended_daily = 0.55 * current_daily_burn + 0.45 * model_daily
        projected_upcoming = blended_daily * remaining_days
    else:
        projected_upcoming = current_daily_burn * remaining_days

    projected_total = round(spent_so_far + projected_upcoming, 2)
    projected_variance = round(original_budget - projected_total, 2)
    safe_daily_allowance = (
        round(max(remaining_budget, 0.0) / remaining_days, 2)
        if remaining_days > 0
        else 0.0
    )

    recommendations: List[str] = []
    if remaining_budget < 0:
        status = "Over Budget"
        recommendations.append(
            f"You have exceeded your ₹{original_budget:,.0f} budget by ₹{abs(remaining_budget):,.0f}."
        )
        recommendations.append("Pause optional shopping/activities and switch to budget dining & local transit.")
    elif projected_variance < 0:
        status = "At Risk"
        daily_cut = round(abs(projected_variance) / max(remaining_days, 1), 0)
        recommendations.append(
            f"At your current pace, you may overshoot by ₹{abs(projected_variance):,.0f}. "
            f"Trim ~₹{daily_cut:,.0f}/day over the remaining {remaining_days} day(s)."
        )
        recommendations.append(f"Keep daily spending under ₹{safe_daily_allowance:,.0f}/day.")
    else:
        status = "On Track"
        recommendations.append(
            f"Your budget is on track with a projected surplus of ₹{projected_variance:,.0f}."
        )
        if remaining_days > 0:
            recommendations.append(f"Recommended daily spending cap: ₹{safe_daily_allowance:,.0f}/day.")

    return {
        "original_budget": round(original_budget, 2),
        "spent_so_far": round(spent_so_far, 2),
        "remaining_budget": remaining_budget,
        "days_elapsed": days_elapsed,
        "remaining_days": remaining_days,
        "current_daily_burn": round(current_daily_burn, 2),
        "projected_upcoming": round(projected_upcoming, 2),
        "projected_total": projected_total,
        "projected_variance": projected_variance,
        "safe_daily_allowance": safe_daily_allowance,
        "status": status,
        "recommendations": recommendations,
    }


def settle_group_expenses(contributions: Dict[str, float]) -> Dict[str, Any]:
    """Calculate minimum transfers to settle a shared trip among group members."""
    if not contributions:
        return {"total": 0.0, "per_person": 0.0, "transfers": []}

    total = sum(contributions.values())
    per_person = total / len(contributions)

    creditors = []
    debtors = []
    for person, paid in contributions.items():
        balance = round(paid - per_person, 2)
        if balance > 0.01:
            creditors.append([person, balance])
        elif balance < -0.01:
            debtors.append([person, -balance])

    creditors.sort(key=lambda x: x[1], reverse=True)
    debtors.sort(key=lambda x: x[1], reverse=True)

    transfers: List[Dict[str, Any]] = []
    i = j = 0
    while i < len(debtors) and j < len(creditors):
        debtor, owe = debtors[i]
        creditor, due = creditors[j]
        amt = round(min(owe, due), 2)
        if amt > 0:
            transfers.append({"from": debtor, "to": creditor, "amount": amt})
        debtors[i][1] = round(owe - amt, 2)
        creditors[j][1] = round(due - amt, 2)
        if debtors[i][1] <= 0.01:
            i += 1
        if creditors[j][1] <= 0.01:
            j += 1

    return {
        "total": round(total, 2),
        "per_person": round(per_person, 2),
        "transfers": transfers,
    }
