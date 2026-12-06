
import pandas as pd
import numpy as np

from itertools import combinations
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load clean data
df = pd.read_csv("data/clean/subscribers.csv")
# STEP 3(a): CORRELATION MATRIX
corr_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

corr_matrix = df[corr_features].corr()

print("\nCORRELATION MATRIX")
print(corr_matrix.round(3))

print("\nPAIRS WITH ABSOLUTE CORRELATION ABOVE 0.9")

for col1, col2 in combinations(corr_features, 2):
    value = corr_matrix.loc[col1, col2]

    if abs(value) > 0.9:
        print(col1, "-", col2, ":", round(value, 3))
# STEP 3(b): SPEND MODEL
# Use only subscribers who have not churned
active = df[df["churned"] == 0].copy()

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

X = active[features]
y = active[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAIN SHAPE:", X_train.shape)
print("TEST SHAPE:", X_test.shape)
# Alpha values
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
# Models
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Ridge": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ]),

    "Lasso": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(max_iter=10000))
    ])
}

results = {}
best_models = {}

for name, pipeline in models.items():

    print("\n", name)

    if name == "Linear Regression":

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="r2"
        )

        pipeline.fit(X_train, y_train)
        best_model = pipeline

        print("Best Alpha: Not Applicable")
        print("CV R2:", round(cv_scores.mean(), 4))
        print("CV Standard Deviation:", round(cv_scores.std(), 4))

    else:

        grid = GridSearchCV(
            pipeline,
            {"model__alpha": alphas},
            cv=5,
            scoring="r2",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        print("Best Alpha:", grid.best_params_["model__alpha"])
        print("CV R2:", round(grid.best_score_, 4))

    # Test predictions
    predictions = best_model.predict(X_test)

    test_r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("Test R2:", round(test_r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

    results[name] = {
        "Test R2": test_r2,
        "MAE": mae,
        "RMSE": rmse
    }

    best_models[name] = best_model
# STEP 3(c): LASSO ZERO COEFFICIENTS
lasso_model = best_models["Lasso"].named_steps["model"]

print("\nLASSO COEFFICIENTS")

for feature, coefficient in zip(features, lasso_model.coef_):
    print(feature, ":", coefficient)

print("\nFEATURES WITH ZERO COEFFICIENTS")

for feature, coefficient in zip(features, lasso_model.coef_):
    if coefficient == 0:
        print(feature)

# STEP 3(d): STABILITY EXPERIMENT
linear_coefficients = []
ridge_coefficients = []

for k in range(5):
    # Random 80% training samples
    X_sub = X_train.sample(frac=0.8, random_state=k)
    y_sub = y_train.loc[X_sub.index]

    # Linear Regression pipeline
    linear_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_pipe.fit(X_sub, y_sub)

    linear_coef = linear_pipe.named_steps["model"].coef_[
        features.index("hours_watched_per_week")
    ]

    linear_coefficients.append(linear_coef)

    # Ridge pipeline
    ridge_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_pipe.fit(X_sub, y_sub)

    ridge_coef = ridge_pipe.named_steps["model"].coef_[
        features.index("hours_watched_per_week")
    ]

    ridge_coefficients.append(ridge_coef)

# Population standard deviation
linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nSTABILITY EXPERIMENT")

print("Linear Regression coefficients:", linear_coefficients)
print("Ridge coefficients:", ridge_coefficients)

print("Linear Regression population STD:", linear_std)
print("Ridge population STD:", ridge_std)

print("\nSPEND MODEL STEP 3 COMPLETED!")

import pandas as pd
import os

# Load Part B test scores
scores = pd.read_csv("outputs/test_scores.csv")

# Load all clean subscriber records
subscribers = pd.read_csv("data/clean/subscribers.csv")

# Load Part C segment assignments
segments = pd.read_csv("outputs/segments.csv")

# Features used by the spend model
spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Get the 480 test subscribers' original features
test_data = scores[["subscriber_id"]].merge(
    subscribers,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Predict next-cycle recharge for all test subscribers
test_data["predicted_next_recharge_inr"] = (
    ridge_pipe.predict(test_data[spend_features])
)

# Add segment names
test_data = test_data.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Combine churn scores and recharge predictions
priority = scores.merge(
    test_data[
        ["subscriber_id", "predicted_next_recharge_inr", "segment_name"]
    ],
    on="subscriber_id",
    how="inner",
    validate="one_to_one"
)

# Calculate revenue at risk
priority["revenue_at_risk_inr"] = (
    priority["churn_probability"] *
    priority["predicted_next_recharge_inr"]
)

# Select top 15 subscribers
priority = priority.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# Required output columns
priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save CSV
os.makedirs("outputs", exist_ok=True)

priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

# Summary
print("Top 15 Revenue at Risk:")
print(priority)

print("\nTotal Revenue at Risk:",
      priority["revenue_at_risk_inr"].sum())

print("Actually Churned:",
      priority["churned"].sum())

print("Total Subscribers:", len(priority))
print("CSV saved successfully!")
