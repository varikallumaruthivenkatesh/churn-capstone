
import sqlite3
import os
from pathlib import Path

print("PROJECT:", os.getcwd())

for db in Path(".").rglob("*.db"):
    print("\nDATABASE:", db.resolve())
    print("SIZE:", db.stat().st_size, "bytes")

    conn = sqlite3.connect(str(db))
    tables = conn.execute("""
        SELECT name FROM sqlite_master
        WHERE type='table'
    """).fetchall()

    print("TABLES:", tables)
    conn.close()
