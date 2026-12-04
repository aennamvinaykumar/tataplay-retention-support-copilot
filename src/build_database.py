import re
import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
DATABASE_PATH = PROJECT_ROOT / "data" / "tataplay.db"
QUERIES_PATH = PROJECT_ROOT / "sql" / "queries.sql"


subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
plans = pd.read_csv(CLEAN_DIR / "plans.csv")

connection = sqlite3.connect(DATABASE_PATH)

subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
recharges.to_sql("recharges", connection, if_exists="replace", index=False)
plans.to_sql("plans", connection, if_exists="replace", index=False)

queries_text = QUERIES_PATH.read_text(encoding="utf-8")
query_parts = re.split(r"-- Q[1-4].*\n", queries_text)
query_parts = [query.strip() for query in query_parts if query.strip()]

query_names = [
    "Q1 Revenue by plan",
    "Q2 Never recharged",
    "Q3 Ranking in a city",
    "Q4 Running total",
]

for query_name, query in zip(query_names, query_parts):
    result = pd.read_sql_query(query, connection)
    print("\n" + query_name)
    print(result.to_string(index=False))

q1_result = pd.read_sql_query(query_parts[0], connection)
premium_row = q1_result[q1_result["plan_name"] == "Premium"]
print("\nPremium rows:", len(premium_row))

q2_result = pd.read_sql_query(query_parts[1], connection)
print("Never recharged subscribers:", len(q2_result))

q4_result = pd.read_sql_query(query_parts[3], connection)
print("TP00010 running-total rows:", len(q4_result))
print("TP00010 final running total:", q4_result["running_total"].iloc[-1])

connection.close()
print("\nDatabase created:", DATABASE_PATH)
