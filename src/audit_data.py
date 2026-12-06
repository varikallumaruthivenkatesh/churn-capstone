
import pandas as pd
import numpy as np


subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")


def audit(df, name):
    print(f"\n========== {name} ==========")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Exact duplicate rows:", df.duplicated().sum())

    print("\nMissing values:")
    for col in df.columns:
        missing = df[col].isna().sum()
        percentage = (missing / len(df)) * 100
        print(f"{col}: {missing} ({percentage:.2f}%)")


audit(subs, "SUBSCRIBERS")
audit(rech, "RECHARGES")


print("\n========== SUBSCRIBER CHECKS ==========")
print("Distinct subscriber IDs:", subs["subscriber_id"].nunique())
print("Blank ages:", subs["age"].isna().sum())
print("Blank payment modes:", subs["payment_mode"].isna().sum())
print("Distinct city spellings:", subs["city"].nunique())
print("Auto renew values:", subs["auto_renew"].value_counts(dropna=False))

print("\n========== RECHARGE CHECKS ==========")
amounts = pd.to_numeric(rech["amount_inr"], errors="coerce")
print("Non-numeric amounts:", amounts.isna().sum())
print("Status spellings:", rech["status"].value_counts(dropna=False))

unknown = ~rech["subscriber_id"].isin(subs["subscriber_id"])
print("Unknown subscriber rows:", unknown.sum())
