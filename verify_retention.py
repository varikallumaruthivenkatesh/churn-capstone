
import json
from collections import Counter
from pathlib import Path

file_path = Path("outputs/retention_briefs.jsonl")

records = []

with open(file_path, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            records.append(json.loads(line))

print("\nFINAL RETENTION VERIFICATION")
print("=" * 40)

print("Total briefs:", len(records))

bands = Counter()
actions = Counter()
threshold_errors = []

for item in records:
    probability = float(item["churn_probability"])

    if probability >= 0.40:
        expected_band = "High"
    elif probability >= 0.20:
        expected_band = "Medium"
    else:
        expected_band = "Low"

    actual_band = item["risk_band"]
    bands[actual_band] += 1

    brief = item["brief"]
    actions[brief["recommended_action"]] += 1

    if actual_band != expected_band:
        threshold_errors.append(item["subscriber_id"])

print("\nTHRESHOLD BAND COUNTS")
for band in ["High", "Medium", "Low"]:
    print(f"{band}: {bands[band]}")

print("\nRECOMMENDED ACTION COUNTS")
for action, count in actions.items():
    print(f"{action}: {count}")

print("\nTHRESHOLD CHECK")
print("Threshold errors:", len(threshold_errors))

print("\nFINAL STATUS")
if len(records) == 15 and not threshold_errors:
    print("SUCCESS: ALL 15 BRIEFS PASSED THRESHOLD CHECK")
else:
    print("CHECK FAILED")
    print("Incorrect subscribers:", threshold_errors)
