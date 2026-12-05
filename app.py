"""TravelGuard AI – Streamlit Chat Assistant & Financial Dashboard."""

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agents.orchestrator import TravelGuardOrchestrator
from database import TravelGuardDB
from models.train_anomaly import train_anomaly_model
from models.train_budget import train_budget_models
from models.train_category import train_category_model
from utils.budget_calculator import settle_group_expenses
from utils.receipt_reader import read_receipt_image
from utils.simulator import DISRUPTION_SCENARIOS, simulate_disruption

st.set_page_config(page_title="TravelGuard AI", page_icon="🛡️", layout="wide")

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 1rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1400px;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
        }
        h1 {
            font-size: 1.75rem !important;
            margin-bottom: 0.4rem !important;
        }
        [data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 0.6rem;
            padding: 0.6rem 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def ensure_models_ready() -> None:
    """Verify saved ML models load cleanly; retrain automatically if missing or incompatible."""
    saved_dir = BASE_DIR / "saved_models"
    checks = [
        (saved_dir / "budget_model.joblib", train_budget_models),
        (saved_dir / "anomaly_model.joblib", train_anomaly_model),
        (saved_dir / "category_model.joblib", train_category_model),
    ]
    import joblib

    for path, trainer in checks:
        needs_train = not path.exists()
        if not needs_train:
            try:
                joblib.load(path)
            except Exception:
                needs_train = True
        if needs_train:
            trainer()


@st.cache_resource
def get_orchestrator() -> TravelGuardOrchestrator:
    ensure_models_ready()
    return TravelGuardOrchestrator()


@st.cache_resource
def get_db() -> TravelGuardDB:
    return TravelGuardDB()


try:
    orchestrator = get_orchestrator()
    db = get_db()
except Exception as exc:
    st.error(f"Failed to initialize TravelGuard AI: {exc}")
    st.stop()

with st.sidebar:
    st.subheader("Active Trip Setup")
    destinations = [
        "Goa", "Manali", "Jaipur", "Kerala", "Mumbai", "Delhi", "Rishikesh",
        "Udaipur", "Andaman", "Bengaluru", "Shimla", "Leh-Ladakh", "Darjeeling",
        "Varanasi", "Agra", "Munnar", "Coorg", "Ooty", "Pondicherry", "Hampi",
        "Kolkata", "Hyderabad", "Chennai", "Pune", "Srinagar", "Amritsar",
        "Mysore", "Kasol", "Spiti Valley", "Kanyakumari",
        "Other (Enter any destination)",
    ]
    selected_dest = st.selectbox("Destination", destinations, index=0)
    if selected_dest == "Other (Enter any destination)":
        custom_dest = st.text_input("Enter any destination", placeholder="e.g., Lonavala, Mussoorie, Tawang...")
        dest = custom_dest.strip().title() if custom_dest.strip() else "Goa"
    else:
        dest = selected_dest

    c_d, c_t = st.columns(2)
    with c_d:
        days = st.number_input("Days", min_value=1, max_value=30, value=5)
    with c_t:
        travelers = st.number_input("Travelers", min_value=1, max_value=10, value=1)

    c_s, c_st = st.columns(2)
    with c_s:
        season = st.selectbox("Season", ["Off-Peak", "Shoulder", "Peak"], index=1)
    with c_st:
        style = st.selectbox("Style", ["Budget", "Standard", "Luxury"], index=1)

    mode = st.selectbox("Transport Mode", ["Bus", "Train", "Flight"], index=2)
    planned_budget = st.number_input("Planned Budget (₹)", min_value=1000, value=20000, step=500)

    if st.button("Save / Predict Trip", use_container_width=True, type="primary"):
        try:
            pred = orchestrator.budget_agent.predict_trip_cost(
                destination=dest,
                duration_days=int(days),
                num_travelers=int(travelers),
                season=season,
                travel_style=style,
                transport_mode=mode,
                planned_budget=float(planned_budget),
            )
            trip_id = db.create_trip(
                destination=dest,
                duration_days=int(days),
                planned_budget=float(planned_budget),
                predicted_cost=pred["estimated_cost"],
                num_travelers=int(travelers),
                season=season,
                travel_style=style,
                transport_mode=mode,
            )
            st.session_state["active_trip_id"] = trip_id
            st.success(f"Trip #{trip_id} saved! Est: ₹{pred['estimated_cost']:,.0f}")
        except Exception as exc:
            st.error(f"Could not predict or save trip: {exc}")

try:
    trips = db.get_trips()
    active_trip_id = st.session_state.get("active_trip_id") or (trips[0]["id"] if trips else None)
    spent_total = sum(e["amount"] for e in db.get_expenses(active_trip_id)) if active_trip_id else 0.0
except Exception as exc:
    trips = []
    active_trip_id = None
    spent_total = 0.0
    st.warning(f"Database read warning: {exc}")

st.title("🛡️ TravelGuard AI – Travel Financial Assistant")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Destination", dest)
m2.metric("Duration / Travelers", f"{int(days)}d · {int(travelers)}p")
m3.metric("Planned Budget", f"₹{planned_budget:,.0f}")
m4.metric("Spent So Far", f"₹{spent_total:,.0f}")

tab_chat, tab_expenses, tab_sim, tab_group = st.tabs(
    ["💬 AI Chat Assistant", "🧾 Expenses & Receipt OCR", "⚡ Disruption Simulator", "🤝 Group Settlement"]
)

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I'm **TravelGuard AI**. Ask me things like:\n"
                    "- *Plan a 5-day trip to Goa within ₹20,000*\n"
                    "- *What if I stay one extra day?*\n"
                    "- *I spent ₹8,500 on seafood dinner — am I spending too much?*\n"
                    "- *How can I reduce my remaining expenses?*"
                ),
            }
        ]

    chat_box = st.container(height=380, border=True)
    with chat_box:
        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    if prompt := st.chat_input("Ask TravelGuard AI about your trip budget or expenses..."):
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with chat_box:
            with st.chat_message("user"):
                st.markdown(prompt)

        try:
            result = orchestrator.handle_query(
                prompt,
                context_override={
                    "destination": dest,
                    "duration_days": int(days),
                    "planned_budget": float(planned_budget),
                    "spent_so_far": spent_total,
                },
            )
            reply_text = result["reply"]
            db.log_prediction(prompt, reply_text, intent=result["intent"], trip_id=active_trip_id)
        except Exception as exc:
            reply_text = f"Sorry, I hit an error while processing that request: `{exc}`"

        st.session_state["messages"].append({"role": "assistant", "content": reply_text})
        with chat_box:
            with st.chat_message("assistant"):
                st.markdown(reply_text)

with tab_expenses:
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("Log Expense & Auto-Detect Anomalies")
        exp_desc = st.text_input("Expense Description", placeholder="e.g., Seafood dinner at beach shack")
        c_amt, c_day = st.columns(2)
        with c_amt:
            exp_amt = st.number_input("Amount (₹)", min_value=1.0, value=650.0, step=50.0)
        with c_day:
            exp_day = st.number_input("Day of Trip", min_value=1, max_value=30, value=1)
        exp_mode = st.selectbox("Payment Mode", ["UPI", "Card", "Cash"])
        if st.button("Add Expense", use_container_width=True, type="primary"):
            try:
                clean_desc = exp_desc.strip() if exp_desc else "Misc expense"
                if active_trip_id is None:
                    active_trip_id = db.create_trip(dest, int(days), float(planned_budget))
                    st.session_state["active_trip_id"] = active_trip_id
                cat_info = orchestrator.expense_agent.categorize_expense(clean_desc)
                anom_info = orchestrator.expense_agent.check_anomaly(
                    amount=float(exp_amt),
                    category=cat_info["predicted_category"],
                    description=clean_desc,
                    day_of_trip=int(exp_day),
                    payment_mode=exp_mode,
                )
                db.add_expense(
                    trip_id=active_trip_id,
                    description=clean_desc,
                    category=cat_info["predicted_category"],
                    amount=float(exp_amt),
                    day_of_trip=int(exp_day),
                    payment_mode=exp_mode,
                    is_anomaly=anom_info["is_anomaly"],
                )
                if anom_info["is_anomaly"]:
                    st.warning(anom_info["alert"])
                else:
                    st.success(f"Logged under **{cat_info['predicted_category']}**: ₹{exp_amt:,.0f}")
            except Exception as exc:
                st.error(f"Could not log expense: {exc}")

    with col2:
        st.subheader("Receipt Scanner (OCR)")
        uploaded = st.file_uploader("Upload Receipt Image", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            try:
                ocr = read_receipt_image(uploaded)
                if ocr["success"]:
                    amt_text = f"₹{ocr['amount']}" if ocr["amount"] is not None else "Not detected"
                    st.info(f"Merchant: **{ocr['merchant']}** | Detected Amount: **{amt_text}**")
                else:
                    st.error(ocr["error"])
            except Exception as exc:
                st.error(f"Receipt scanning failed: {exc}")

    try:
        exp_rows = db.get_expenses(active_trip_id) if active_trip_id else []
    except Exception as exc:
        exp_rows = []
        st.error(f"Failed to load expenses: {exc}")

    if exp_rows:
        df_exp = pd.DataFrame(exp_rows)
        t_col, p_col = st.columns([1.4, 1], gap="large")
        with t_col:
            st.dataframe(
                df_exp[["day_of_trip", "description", "category", "amount", "payment_mode", "is_anomaly"]],
                use_container_width=True,
                height=240,
            )
        with p_col:
            if PLOTLY_AVAILABLE:
                try:
                    fig = px.pie(df_exp, names="category", values="amount", title="Spend Breakdown", height=260)
                    fig.update_layout(margin=dict(t=35, b=10, l=10, r=10))
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as exc:
                    st.warning(f"Could not render chart: {exc}")

with tab_sim:
    s_col1, s_col2 = st.columns([1, 1.2], gap="large")
    with s_col1:
        st.subheader("Travel Disruption & What-If Simulator")
        scenario = st.selectbox("Select Scenario", list(DISRUPTION_SCENARIOS.keys()))
        base_cost = float(orchestrator.last_trip_context.get("estimated_cost", planned_budget))
        run_sim = st.button("Run Simulation", use_container_width=True, type="primary")
    with s_col2:
        st.subheader("Simulation Impact")
        if run_sim:
            try:
                sim = simulate_disruption(scenario, base_cost, int(days), planned_budget=float(planned_budget))
                sm1, sm2 = st.columns(2)
                sm1.metric("Additional Impact", f"₹{sim['impact_cost']:,.0f}")
                sm2.metric("Revised Total Cost", f"₹{sim['revised_total']:,.0f}")
                st.info(sim["advice"])
            except Exception as exc:
                st.error(f"Simulation failed: {exc}")
        else:
            st.caption("Select a scenario and click **Run Simulation** to view cost impact.")

with tab_group:
    g_col1, g_col2 = st.columns([1, 1.2], gap="large")
    with g_col1:
        st.subheader("Group Expense Settlement")
        raw_names = st.text_area(
            "Member contributions (`Name: Amount` per line)",
            "Aarav: 6500\nDiya: 4200\nRohan: 2800",
            height=140,
        )
        calc_btn = st.button("Calculate Settlement", use_container_width=True, type="primary")
    with g_col2:
        st.subheader("Settlement Plan")
        if calc_btn:
            contribs = {}
            invalid_lines = []
            for line in raw_names.splitlines():
                if not line.strip():
                    continue
                if ":" not in line:
                    invalid_lines.append(line)
                    continue
                name, val = line.split(":", 1)
                try:
                    amt = float(val.strip().replace(",", ""))
                    if amt < 0 or not name.strip():
                        invalid_lines.append(line)
                    else:
                        contribs[name.strip()] = contribs.get(name.strip(), 0.0) + amt
                except ValueError:
                    invalid_lines.append(line)

            if invalid_lines:
                st.warning(f"Ignored invalid line(s): {', '.join(invalid_lines)}")

            if not contribs:
                st.error("Please enter at least one valid `Name: Amount` entry.")
            else:
                try:
                    res = settle_group_expenses(contribs)
                    gm1, gm2 = st.columns(2)
                    gm1.metric("Total Group Spend", f"₹{res['total']:,.2f}")
                    gm2.metric("Per Person Share", f"₹{res['per_person']:,.2f}")
                    if not res["transfers"]:
                        st.success("Everyone is already settled!")
                    for t in res["transfers"]:
                        st.write(f"- **{t['from']}** pays **{t['to']}** → ₹{t['amount']:,.2f}")
                except Exception as exc:
                    st.error(f"Could not calculate settlement: {exc}")
        else:
            st.caption("Enter contributions and click **Calculate Settlement**.")
