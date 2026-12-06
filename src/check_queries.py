
import pandas as pd
import sqlite3
from pathlib import Path

conn = sqlite3.connect("data/tataplay.db")

with open("sql/queries.sql", "r") as file:
    queries = file.read()

results = [
    pd.read_sql_query(q, conn)
    for q in queries.split(";")
    if q.strip()
]

conn.close()

if len(results) != 4:
    raise ValueError(f"Expected 4 queries, found {len(results)}")

q1, q2, q3, q4 = results

print("\n========== Q1: REVENUE BY PLAN ==========")
print(q1.to_string(index=False))

print("\n--- Q1 PANDAS GROUPBY CROSS-CHECK ---")

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

successful = rech[rech["status"] == "success"]

merged = successful.merge(
    subs[["subscriber_id", "plan_id"]],
    on="subscriber_id"
).merge(
    plans[["plan_id", "plan_name"]],
    on="plan_id"
)

grouped = merged.groupby("plan_name").agg(
    total_revenue=("amount_inr", "sum"),
    avg_revenue=("amount_inr", "mean"),
    unique_subscribers=("subscriber_id", "nunique")
).reset_index()

grouped["avg_revenue"] = grouped["avg_revenue"].round(2)

print(grouped.to_string(index=False))

print("\n========== Q2: NEVER RECHARGED ==========")
print("Total subscribers:", len(q2))
print("Tenure months = 0:", (q2["tenure_months"] == 0).sum())
print(q2.to_string(index=False))

print("\n========== Q3: CITY RANKING ==========")
print("Rank 1 subscriber counts:")
print(
    q3[["city", "rank_one_count"]]
    .drop_duplicates()
    .sort_values("city")
    .to_string(index=False)
)

print("\nKolkata first four rows:")
print(
    q3[q3["city"] == "Kolkata"]
    .head(4)
    .to_string(index=False)
)

print("\n========== Q4: RUNNING TOTAL ==========")
print(q4.to_string(index=False))

print("\nFinal running total:", q4["running_total"].iloc[-1])

print("\n========== ACCEPTANCE FILE CHECK ==========")

required_files = [
    "data/clean/subscribers.csv",
    "data/clean/recharges.csv",
    "data/clean/plans.csv",
    "data/tataplay.db",
    "sql/queries.sql",
    "README.md"
]

for filename in required_files:
    print(filename, ":", "EXISTS" if Path(filename).exists() else "MISSING")

print("\n========== VERIFICATION FINISHED ==========")
