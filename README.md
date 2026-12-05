# TravelGuard AI

An AI-powered travel financial assistant combining Machine Learning (Regression, Isolation Forest, TF-IDF + Logistic Regression), dynamic re-budgeting, OCR receipt parsing, disruption simulation, SQLite persistence, and a Streamlit chat interface.

## Project Structure

- `app.py` — Streamlit chat assistant & financial dashboard
- `database.py` — SQLite persistence for users, trips, expenses, predictions, and alerts
- `dataset/` — `travel_costs.csv` and `expenses.csv`
- `models/` — `train_budget.py`, `train_anomaly.py`, `train_category.py`
- `agents/` — `orchestrator.py`, `budget_agent.py`, `expense_agent.py`, `recommendation_agent.py`
- `utils/` — `preprocessing.py`, `budget_calculator.py`, `receipt_reader.py`, `simulator.py`
- `saved_models/` — Trained `.joblib` model artifacts

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train models:
   ```bash
   python models/train_budget.py
   python models/train_anomaly.py
   python models/train_category.py
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
