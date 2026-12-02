"""
SQLite database integration for prediction history.
"""

import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DATABASE_PATH

logger = logging.getLogger(__name__)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id     TEXT,
    model_name      TEXT    NOT NULL,
    prediction_date TEXT    NOT NULL,
    churn_status    TEXT    NOT NULL,
    churn_score     REAL    NOT NULL,
    risk_category   TEXT    NOT NULL
);
"""


# ─── Connection management ────────────────────────────────────────────────────

@contextmanager
def get_connection():
    """Context manager that opens/closes a SQLite connection safely."""
    os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialise_database():
    """Create the prediction_history table if it does not exist."""
    with get_connection() as conn:
        conn.execute(CREATE_TABLE_SQL)
    logger.info("Database initialised at %s", DATABASE_PATH)


# ─── CRUD operations ──────────────────────────────────────────────────────────

def insert_prediction(
    customer_id: str,
    model_name: str,
    churn_status: str,
    churn_score: float,
    risk_category: str,
) -> int:
    """Insert a prediction record. Returns the new row id."""
    sql = """
        INSERT INTO prediction_history
            (customer_id, model_name, prediction_date, churn_status, churn_score, risk_category)
        VALUES (?, ?, ?, ?, ?, ?)
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        cursor = conn.execute(
            sql, (customer_id, model_name, now, churn_status, round(churn_score, 4), risk_category)
        )
        row_id = cursor.lastrowid
    logger.info("Inserted prediction id=%d for customer=%s", row_id, customer_id)
    return row_id


def get_all_predictions(
    model_filter: str | None = None,
    risk_filter: str | None = None,
    search_customer: str | None = None,
) -> pd.DataFrame:
    """Retrieve prediction history with optional filters."""
    conditions = []
    params = []

    if model_filter and model_filter != "All":
        conditions.append("model_name = ?")
        params.append(model_filter)
    if risk_filter and risk_filter != "All":
        conditions.append("risk_category = ?")
        params.append(risk_filter)
    if search_customer and search_customer.strip():
        conditions.append("customer_id LIKE ?")
        params.append(f"%{search_customer.strip()}%")

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    sql = f"""
        SELECT id, customer_id, model_name, prediction_date,
               churn_status, churn_score, risk_category
        FROM prediction_history
        {where}
        ORDER BY id DESC
    """
    with get_connection() as conn:
        df = pd.read_sql_query(sql, conn, params=params)
    return df


def delete_prediction(row_id: int):
    """Delete a single prediction record by id."""
    with get_connection() as conn:
        conn.execute("DELETE FROM prediction_history WHERE id = ?", (row_id,))
    logger.info("Deleted prediction id=%d", row_id)


def delete_all_predictions():
    """Remove all records from prediction_history."""
    with get_connection() as conn:
        conn.execute("DELETE FROM prediction_history")
    logger.info("All prediction history deleted.")


def get_prediction_count() -> int:
    """Return the total number of stored predictions."""
    with get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) as cnt FROM prediction_history").fetchone()
    return int(row["cnt"])


def export_to_csv(filepath: str):
    """Export prediction history to a CSV file."""
    df = get_all_predictions()
    df.to_csv(filepath, index=False)
    logger.info("Prediction history exported to %s", filepath)
    return df
