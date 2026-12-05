"""SQLite persistence layer for TravelGuard AI (users, trips, expenses, predictions, alerts)."""

import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / os.getenv("DATABASE_PATH", "travelguard.db")


class TravelGuardDB:
    """Lightweight SQLite database manager for TravelGuard AI."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS trips (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER DEFAULT 1,
                    destination TEXT NOT NULL,
                    duration_days INTEGER NOT NULL,
                    num_travelers INTEGER DEFAULT 1,
                    season TEXT DEFAULT 'Shoulder',
                    travel_style TEXT DEFAULT 'Standard',
                    transport_mode TEXT DEFAULT 'Flight',
                    planned_budget REAL NOT NULL,
                    predicted_cost REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS expenses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trip_id INTEGER NOT NULL,
                    day_of_trip INTEGER DEFAULT 1,
                    description TEXT NOT NULL,
                    category TEXT NOT NULL,
                    amount REAL NOT NULL,
                    payment_mode TEXT DEFAULT 'UPI',
                    is_anomaly INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (trip_id) REFERENCES trips(id)
                );

                CREATE TABLE IF NOT EXISTS predictions_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trip_id INTEGER,
                    query TEXT NOT NULL,
                    intent TEXT,
                    response TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trip_id INTEGER,
                    alert_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    severity TEXT DEFAULT 'WARNING',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            cur = conn.execute("SELECT COUNT(*) FROM users")
            if cur.fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO users (name, email) VALUES (?, ?)",
                    ("Default Traveler", "traveler@travelguard.ai"),
                )

    def create_trip(
        self,
        destination: str,
        duration_days: int,
        planned_budget: float,
        predicted_cost: float | None = None,
        num_travelers: int = 1,
        season: str = "Shoulder",
        travel_style: str = "Standard",
        transport_mode: str = "Flight",
        user_id: int = 1,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trips (
                    user_id, destination, duration_days, num_travelers,
                    season, travel_style, transport_mode, planned_budget, predicted_cost
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    destination,
                    duration_days,
                    num_travelers,
                    season,
                    travel_style,
                    transport_mode,
                    planned_budget,
                    predicted_cost,
                ),
            )
            return int(cur.lastrowid)

    def get_trips(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM trips ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def add_expense(
        self,
        trip_id: int,
        description: str,
        category: str,
        amount: float,
        day_of_trip: int = 1,
        payment_mode: str = "UPI",
        is_anomaly: bool = False,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO expenses (
                    trip_id, day_of_trip, description, category, amount, payment_mode, is_anomaly
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (trip_id, day_of_trip, description, category, amount, payment_mode, int(is_anomaly)),
            )
            if is_anomaly:
                conn.execute(
                    "INSERT INTO alerts (trip_id, alert_type, message, severity) VALUES (?, ?, ?, ?)",
                    (
                        trip_id,
                        "ANOMALY",
                        f"Unusual {category} expense detected: '{description}' (₹{amount:,.0f})",
                        "HIGH",
                    ),
                )
            return int(cur.lastrowid)

    def get_expenses(self, trip_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if trip_id is not None:
                rows = conn.execute(
                    "SELECT * FROM expenses WHERE trip_id = ? ORDER BY id DESC", (trip_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM expenses ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def get_alerts(self, trip_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if trip_id is not None:
                rows = conn.execute(
                    "SELECT * FROM alerts WHERE trip_id = ? ORDER BY id DESC", (trip_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM alerts ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def log_prediction(
        self, query: str, response: str, intent: str = "general", trip_id: Optional[int] = None
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO predictions_log (trip_id, query, intent, response) VALUES (?, ?, ?, ?)",
                (trip_id, query, intent, response),
            )
