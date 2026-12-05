"""Orchestrator agent: routes user queries to ML tools (with optional LangGraph + LLM support)."""

import os
import re
from typing import Dict, Any, Optional

from agents.budget_agent import BudgetAgent
from agents.expense_agent import ExpenseAgent
from agents.recommendation_agent import RecommendationAgent
from utils.simulator import simulate_extra_days

KNOWN_DESTINATIONS = [
    "Goa", "Manali", "Jaipur", "Kerala", "Mumbai", "Delhi",
    "Rishikesh", "Udaipur", "Andaman", "Bengaluru", "Shimla",
    "Leh-Ladakh", "Ladakh", "Darjeeling", "Varanasi", "Agra",
    "Munnar", "Coorg", "Ooty", "Pondicherry", "Hampi", "Kolkata",
    "Hyderabad", "Chennai", "Pune", "Srinagar", "Amritsar",
    "Mysore", "Kasol", "Spiti Valley", "Kanyakumari",
]

try:
    from langgraph.graph import StateGraph, END  # noqa: F401
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False


class TravelGuardOrchestrator:
    """Routes natural-language travel finance queries to ML models & calculators."""

    def __init__(self):
        self.budget_agent = BudgetAgent()
        self.expense_agent = ExpenseAgent()
        self.recommendation_agent = RecommendationAgent()
        self.last_trip_context: Dict[str, Any] = {
            "destination": "Goa",
            "duration_days": 5,
            "planned_budget": 20000.0,
            "estimated_cost": 18500.0,
            "spent_so_far": 0.0,
            "days_elapsed": 0,
        }

    @staticmethod
    def _extract_destination(text: str, default: str = "Goa") -> str:
        lower = text.lower()
        for dest in KNOWN_DESTINATIONS:
            if dest.lower() in lower:
                return dest
        # Fallback: extract custom Indian destination from phrases like "trip to Lonavala"
        m = re.search(
            r"(?:trip|travel|going|visit|visiting|plan)\s+(?:to|in)\s+([A-Za-z][A-Za-z\s\-]{1,25}?)(?:\s+(?:for|with|within|under|in|on|by)|[.,?!]|$)",
            text,
            flags=re.IGNORECASE,
        )
        if m:
            candidate = m.group(1).strip().title()
            if candidate and candidate.lower() not in {"india", "a", "the", "my"}:
                return candidate
        return default

    @staticmethod
    def _extract_days(text: str, default: int = 5) -> int:
        m = re.search(r"(\d+)\s*(?:-\s*)?(?:day|days|night|nights)\b", text, flags=re.IGNORECASE)
        return int(m.group(1)) if m else default

    @staticmethod
    def _extract_amount(text: str) -> Optional[float]:
        # Prefer numbers with currency symbol or >= 3 digits
        m = re.search(r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)", text, flags=re.IGNORECASE)
        if m:
            return float(m.group(1).replace(",", ""))
        nums = re.findall(r"\b(\d[\d,]{2,})\b", text)
        if nums:
            return float(nums[-1].replace(",", ""))
        return None

    def classify_intent(self, query: str) -> str:
        q = query.lower()
        if any(w in q for w in ["extra day", "additional day", "extend", "what if", "delay", "disruption"]):
            return "simulate"
        if any(w in q for w in ["spending too much", "anomaly", "unusual", "overcharge", "spent ₹", "spent rs"]):
            return "anomaly"
        if any(w in q for w in ["reduce", "save money", "cut", "remaining", "re-budget", "rebudget"]):
            return "recommend"
        if any(w in q for w in ["categorize", "category", "classify"]):
            return "categorize"
        return "budget_plan"

    def handle_query(self, query: str, context_override: Dict[str, Any] | None = None) -> Dict[str, Any]:
        if context_override:
            self.last_trip_context.update({k: v for k, v in context_override.items() if v is not None})

        intent = self.classify_intent(query)

        if intent == "budget_plan":
            dest = self._extract_destination(query, self.last_trip_context["destination"])
            days = self._extract_days(query, self.last_trip_context["duration_days"])
            budget = self._extract_amount(query) or self.last_trip_context["planned_budget"]

            res = self.budget_agent.predict_trip_cost(
                destination=dest,
                duration_days=days,
                planned_budget=budget,
            )
            self.last_trip_context.update(
                {
                    "destination": res["destination"],
                    "duration_days": res["duration_days"],
                    "planned_budget": budget,
                    "estimated_cost": res["estimated_cost"],
                }
            )
            rem = res["remaining_budget"]
            status_line = (
                f"Your estimated remaining budget is **₹{rem:,.0f}**. Your budget appears sufficient under current assumptions."
                if rem is not None and rem >= 0
                else f"Your estimated cost exceeds your planned budget by **₹{abs(rem):,.0f}**."
            )
            reply = (
                f"I estimated your **{res['duration_days']}-day {res['destination']}** trip using the trained "
                f"`{res['model_used']}` model:\n\n"
                f"### Estimated Trip Cost: ₹{res['estimated_cost']:,.0f}\n"
                f"- Planned Budget: ₹{budget:,.0f}\n"
                f"- {status_line}"
            )
            return {"intent": intent, "reply": reply, "data": res}

        if intent == "simulate":
            extra = 1
            m = re.search(r"(\d+)\s*(?:extra|more|additional)\s*day", query, flags=re.IGNORECASE)
            if m:
                extra = int(m.group(1))
            base_cost = float(self.last_trip_context["estimated_cost"])
            base_days = int(self.last_trip_context["duration_days"])
            planned = float(self.last_trip_context["planned_budget"])

            sim = simulate_extra_days(base_cost, base_days, extra_days=extra, planned_budget=planned)
            reply = (
                f"I simulated **{extra} additional day(s)** for your **{self.last_trip_context['destination']}** trip:\n\n"
                f"- Estimated additional expense: **₹{sim['additional_expense']:,.0f}**\n"
                f"- Revised estimated trip cost: **₹{sim['revised_total']:,.0f}**\n"
                f"- Recommendation: {sim['advice']}"
            )
            return {"intent": intent, "reply": reply, "data": sim}

        if intent == "anomaly":
            amount = self._extract_amount(query)
            if amount is not None:
                cat_res = self.expense_agent.categorize_expense(query)
                anom = self.expense_agent.check_anomaly(
                    amount=amount,
                    category=cat_res["predicted_category"],
                    description=query,
                )
                reply = (
                    f"**Expense Check ({anom['category']}):**\n\n"
                    f"- {anom['alert']}\n"
                    f"- Z-score vs. historical {anom['category']} mean: `{anom['z_score']}`"
                )
                return {"intent": intent, "reply": reply, "data": anom}

            # Otherwise evaluate overall spending pace
            rebudget = self.recommendation_agent.recommend_for_rebudget(
                original_budget=float(self.last_trip_context["planned_budget"]),
                spent_so_far=float(self.last_trip_context.get("spent_so_far", 0.0)),
                total_days=int(self.last_trip_context["duration_days"]),
                days_elapsed=int(self.last_trip_context.get("days_elapsed", 1)),
                predicted_total_cost=float(self.last_trip_context["estimated_cost"]),
            )
            reply = (
                f"**Spending Pace Check — Status: {rebudget['status']}**\n\n"
                f"- Spent so far: ₹{rebudget['spent_so_far']:,.0f} | Remaining: ₹{rebudget['remaining_budget']:,.0f}\n"
                f"- Safe daily allowance: ₹{rebudget['safe_daily_allowance']:,.0f}/day\n"
                + "\n".join(f"- {r}" for r in rebudget["recommendations"])
            )
            return {"intent": intent, "reply": reply, "data": rebudget}

        if intent == "categorize":
            cat = self.expense_agent.categorize_expense(query)
            reply = (
                f"Predicted category: **{cat['predicted_category']}** "
                f"(confidence: {cat['confidence']*100:.1f}%)."
            )
            return {"intent": intent, "reply": reply, "data": cat}

        # Default: recommend / reduce expenses
        rebudget = self.recommendation_agent.recommend_for_rebudget(
            original_budget=float(self.last_trip_context["planned_budget"]),
            spent_so_far=float(self.last_trip_context.get("spent_so_far", 0.0)),
            total_days=int(self.last_trip_context["duration_days"]),
            days_elapsed=int(self.last_trip_context.get("days_elapsed", 1)),
            predicted_total_cost=float(self.last_trip_context["estimated_cost"]),
        )
        reply = (
            f"**Dynamic Re-Budgeting & Cost-Saving Plan ({rebudget['status']}):**\n\n"
            f"- Remaining budget: ₹{rebudget['remaining_budget']:,.0f} "
            f"(Safe daily cap: ₹{rebudget['safe_daily_allowance']:,.0f}/day)\n"
            + "\n".join(f"- {r}" for r in rebudget["recommendations"])
        )
        return {"intent": intent, "reply": reply, "data": rebudget}
