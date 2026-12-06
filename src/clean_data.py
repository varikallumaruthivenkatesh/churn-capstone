import pandas as pd
subs = pd.read_csv("data/raw/subscribers.csv")
print("Original auto renew values:")
print(subs["auto_renew"].value_counts(dropna=False))
print("First 5 rows of subscribers dataset:",subs.head(), sep="\n")
print("Rows and Columns of subscribers dataset:",subs.shape, sep="\n")
print("Number of duplicates:",subs.duplicated().sum(), sep="\n")
subs=subs.drop_duplicates()
print("Rows and Columns of subscribers dataset:",subs.shape, sep="\n")
subs["city"]=subs["city"].str.strip().str.lower()
city_map = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad",
    "mumbai": "Mumbai",
    "delhi": "Delhi",
    "chennai": "Chennai",
    "bengaluru": "Bengaluru",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata"
}
subs["city"] = subs["city"].map(city_map)
subs["auto_renew"]=(
subs["auto_renew"].str.strip().str.lower().map({"yes": "Yes","y":"Yes","no": "No","n":"No"})
)
subs["age"]=pd.to_numeric(subs["age"], errors="coerce")
subs.loc[~subs["age"].between(10,100),"age"]=pd.NA
print("\n===== TASK 3 CLEANING RESULTS =====")

print("\nCity counts:")
print(subs["city"].value_counts())

print("\nAuto renew counts:")
print(subs["auto_renew"].value_counts())

print("\nMissing ages:", subs["age"].isna().sum())
print("Missing payment modes:", subs["payment_mode"].isna().sum())

print("\nFinal subscriber shape:", subs.shape)

#recharges dataset cleaning
rech = pd.read_csv("data/raw/recharges.csv")
print("\nFirst 5 rows of recharges dataset:",rech.head(), sep="\n")
print("Recharge shape:",rech.shape, sep="\n")
print("Number of duplicated rows:",rech.duplicated().sum(), sep="\n")
rech=rech.drop_duplicates()
rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
print("Recharge shape after removing unknown subscribers:", rech.shape)

rech["status"] = rech["status"].str.strip().str.lower()
print(rech["status"].value_counts())


rech["amount_inr"] = (
    rech["amount_inr"]
    .astype(str)
    .str.replace("INR", "", regex=False)
    .str.strip()
)

rech["amount_inr"] = pd.to_numeric(
    rech["amount_inr"],
    errors="coerce"
)

monthly_map = subs.drop_duplicates(
    "subscriber_id"
).set_index("subscriber_id")["monthly_recharge_inr"]

monthly_map = pd.to_numeric(monthly_map, errors="coerce")

invalid = rech["amount_inr"].isna()

rech.loc[invalid, "amount_inr"] = (
    rech.loc[invalid, "subscriber_id"]
    .map(monthly_map)
    .astype("float64")
)

print("Rebuilt amounts:", invalid.sum())
print("Remaining invalid amounts:", rech["amount_inr"].isna().sum())

rech["recharge_date"] = pd.to_datetime(
    rech["recharge_date"],
    errors="coerce"
)

print("\nRecharge status counts:")
print(rech["status"].value_counts())

print("\nTotal successful recharge amount:")
print(
    rech.loc[
        rech["status"] == "success",
        "amount_inr"
    ].sum()
)

print("\nFinal recharge shape:", rech.shape)

import os
import shutil

os.makedirs("data/clean", exist_ok=True)

subs.to_csv("data/clean/subscribers.csv", index=False)
rech.to_csv("data/clean/recharges.csv", index=False)

shutil.copy2(
    "data/raw/plans.csv",
    "data/clean/plans.csv"
)

print("\nAll clean datasets saved successfully!")


import sqlite3

conn = sqlite3.connect("data/tataplay.db")

subs.to_sql("subscribers", conn, if_exists="replace", index=False)
rech.to_sql("recharges", conn, if_exists="replace", index=False)

plans = pd.read_csv("data/clean/plans.csv")
plans.to_sql("plans", conn, if_exists="replace", index=False)

conn.close()

print("Database created successfully!")