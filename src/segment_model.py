import pandas as pd
import numpy as np
from  pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df=pd.read_csv("data/clean/subscribers.csv")
print(df.shape)
features=['tenure_months','hours_watched_per_week','monthly_recharge_inr']
X=df[features]
print("\nMissing values in the features:\n", X.isnull().sum())
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })

results_df = pd.DataFrame(results)

print("\nK-MEANS CLUSTERING RESULTS")
print(results_df.round(3).to_string(index=False))

Path("outputs").mkdir(exist_ok=True)

results_df.to_csv(
    "outputs/kmeans_comparison.csv",
    index=False
)

print("\nResults saved successfully!")
selected_k = 4
print("\nSelected K:", selected_k)

kmeans = KMeans(
    n_clusters=selected_k,
    n_init=10,
    random_state=42
)
df["segment_id"]= kmeans.fit_predict(X_scaled)
profile=df.groupby("segment_id").agg(segment_size=('segment_id','count'),
                                      mean_tenure=('tenure_months','mean'),
                                        mean_weekly_hours=('hours_watched_per_week','mean'),
                                        mean_recharge=('monthly_recharge_inr','mean'),
                                        churn_rate=('churned','mean')
)
profile["churn_rate"] = profile["churn_rate"]*100
print("\nSegment Profile:\n", profile.round(2))
premium_id=profile["mean_recharge"].idxmax()
atrisk_id=profile["churn_rate"].idxmax()

# Name remaining segments using weekly hours
remaining = [
    i for i in profile.index
    if i not in [premium_id, atrisk_id]
]

remaining = sorted(
    remaining,
    key=lambda i: profile.loc[i, "mean_weekly_hours"],
    reverse=True
)

segment_names = {
    premium_id: "Premium",
    atrisk_id: "At-Risk",
    remaining[0]: "Engaged",
    remaining[1]: "Developing"
}

df["segment_name"] = df["segment_id"].map(segment_names)

# Display business recommendations
actions = {
    "Premium": "Provide loyalty rewards and exclusive plans",
    "At-Risk": "Offer retention discounts and personal support",
    "Engaged": "Encourage premium plan upgrades",
    "Developing": "Improve engagement through targeted offers"
}

print("\nSEGMENT NAMES AND ACTIONS")

for segment_id, name in segment_names.items():
    print(
        segment_id,
        name,
        "-",
        actions[name]
    )

# Assign a new subscriber manually
new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])


new_scaled = scaler.transform(new_subscriber[features])


distances = kmeans.transform(new_scaled)[0]

nearest_id = np.argmin(distances)

print("\nNEW SUBSCRIBER DISTANCES")
print(distances)

print("Nearest segment:", segment_names[nearest_id])
print("Nearest distance:", distances[nearest_id])


predicted_id = kmeans.predict(new_scaled)[0]

print("KMeans prediction:", predicted_id)
print("Prediction agrees:", nearest_id == predicted_id)


segments = df[[
    "subscriber_id",
    "segment_id",
    "segment_name"
]]

segments.to_csv("outputs/segments.csv", index=False)

print("\nTotal subscribers:", len(segments))
print("Segments CSV saved successfully!")




