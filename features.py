
import sqlite3
import pandas as pd
import numpy as np

SNAPSHOT = "2026-03-31"
START_DATE = "2025-10-01"

def build_features(subscriber_id, db_path="data/tataplay.db"):

    conn = sqlite3.connect(db_path)

    try:
        subscriber = pd.read_sql_query(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            LIMIT 1
            """,
            conn,
            params=(subscriber_id,)
        )

        if subscriber.empty:
            raise ValueError(f"Subscriber not found: {subscriber_id}")

        recharge = pd.read_sql_query(
            """
            SELECT
                COALESCE(SUM(
                    CASE WHEN LOWER(TRIM(status)) = 'success'
                    THEN 1 ELSE 0 END
                ), 0) AS n_success_6m,

                COALESCE(SUM(
                    CASE WHEN LOWER(TRIM(status)) = 'failed'
                    THEN 1 ELSE 0 END
                ), 0) AS n_failed_6m,

                MAX(
                    CASE WHEN LOWER(TRIM(status)) = 'success'
                    THEN recharge_date END
                ) AS last_success_date

            FROM recharges
            WHERE subscriber_id = ?
              AND recharge_date >= ?
              AND recharge_date <= ?
            """,
            conn,
            params=(subscriber_id, START_DATE, SNAPSHOT)
        )

    finally:
        conn.close()

    row = subscriber.iloc[0].to_dict()
    counts = recharge.iloc[0]

    row["n_success_6m"] = int(counts["n_success_6m"])
    row["n_failed_6m"] = int(counts["n_failed_6m"])

    if pd.notna(counts["last_success_date"]):
        row["recency_days"] = (
            pd.Timestamp(SNAPSHOT)
            - pd.to_datetime(counts["last_success_date"])
        ).days
    else:
        row["recency_days"] = np.nan

    df = pd.DataFrame([row])

    # Missing SQL/Python None values must become NaN
    df = df.replace({None: np.nan})

    required_columns = [
    "city",
    "plan_id",
    "tenure_months",
    "age",
    "payment_mode",
    "auto_renew",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

    return df[required_columns]