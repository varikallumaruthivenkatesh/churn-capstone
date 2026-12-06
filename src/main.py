import pandas as pd
import sqlite3

conn = sqlite3.connect("data/tataplay.db")

with open("sql/queries.sql", "r") as file:
    queries = file.read()

for i, query in enumerate(queries.split(";"), 1):
    if query.strip():
        print(f"\nQUERY {i} RESULT:")
        result = pd.read_sql_query(query, conn)
        print(result)

conn.close()