import pandas as pd
import numpy as np
subs=pd.read_csv('data/clean/subscribers.csv')
rech=pd.read_csv('data/clean/recharges.csv')
print(subs.shape)
print(rech.shape)
print(subs.columns)
print(rech.columns)
print(subs.head())
print(rech.head())
print(rech['status'].value_counts(dropna=False))
cutoff = pd.Timestamp('2026-03-31')
start_date = pd.Timestamp('2025-10-01')

rech['recharge_date'] = pd.to_datetime(rech['recharge_date'])

recent_rech = rech[
    (rech['recharge_date'] >= start_date) &
    (rech['recharge_date'] <= cutoff)
]
features = recent_rech.groupby('subscriber_id').agg(
    n_success_6m=('status', lambda x: (x == 'success').sum()),
    n_failed_6m=('status', lambda x: (x == 'failed').sum())
).reset_index()
last_success = (
    recent_rech[recent_rech['status'] == 'success']
    .groupby('subscriber_id')['recharge_date']
    .max()
    .reset_index()
)

last_success = last_success.rename(
    columns={'recharge_date': 'last_success_date'}
)
features = features.merge(
    last_success, on='subscriber_id', how='left'
)

features['recency_days'] = (
    cutoff - features['last_success_date']
).dt.days
model_data = subs.merge(
    features, on='subscriber_id', how='left'
)

model_data['n_success_6m'] = model_data['n_success_6m'].fillna(0)
model_data['n_failed_6m'] = model_data['n_failed_6m'].fillna(0)
print(model_data.shape)
print(model_data[['n_success_6m', 'n_failed_6m', 'recency_days']].head())
print(model_data.isnull().sum())
print(model_data.columns.tolist())
model_data=model_data.drop(columns=['last_success_date'])
print(model_data.columns.tolist())
print(model_data.shape)
from sklearn.model_selection import train_test_split
X=model_data.drop(columns=['subscriber_id','churned'])
y=model_data['churned']
X_train_val,X_test,y_train_val,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

X_train,X_val,y_train,y_val=train_test_split(X_train_val,y_train_val,test_size=0.25,random_state=42,stratify=y_train_val)
print("Train shape:",X_train.shape)
print("Validation shape:",X_val.shape)
print("Test shape:",X_test.shape)
print("churn counts")
print(y_train.value_counts())
print(y_val.value_counts())
print(y_test.value_counts())

from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score

# Function to build the model pipeline
def build_pipeline(data):
    data = data.copy()

    if 'closure_request_logged' in data.columns:
        data['closure_request_logged'] = data['closure_request_logged'].astype('object')

    num_cols = data.select_dtypes(include='number').columns.tolist()
    cat_cols = data.select_dtypes(exclude='number').columns.tolist()

    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ]), cat_cols)
    ])

    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

# Model WITH leakage
leak_cols = ['closure_request_logged', 'next_cycle_recharge_inr']

model_leak = build_pipeline(X_train)
model_leak.fit(X_train, y_train)
pred_leak = model_leak.predict(X_val)

# Model WITHOUT leakage
X_train_clean = X_train.drop(columns=leak_cols)
X_val_clean = X_val.drop(columns=leak_cols)

model_clean = build_pipeline(X_train_clean)
model_clean.fit(X_train_clean, y_train)
pred_clean = model_clean.predict(X_val_clean)

print("WITH LEAKAGE")
print("Accuracy:", accuracy_score(y_val, pred_leak))
print("F1:", f1_score(y_val, pred_leak))

print("\nWITHOUT LEAKAGE")
print("Accuracy:", accuracy_score(y_val, pred_clean))
print("F1:", f1_score(y_val, pred_clean))

from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Remove leakage columns from all three sets
leak_cols = ['closure_request_logged', 'next_cycle_recharge_inr']

X_train_clean = X_train.drop(columns=leak_cols)
X_val_clean = X_val.drop(columns=leak_cols)
X_test_clean = X_test.drop(columns=leak_cols)

# Numeric and categorical columns
num_cols = [
    'tenure_months', 'age', 'add_on_count',
    'monthly_recharge_inr', 'hours_watched_per_week',
    'hd_hours_per_week', 'sports_hours_per_week',
    'channels_watched', 'support_calls_90d',
    'n_success_6m', 'n_failed_6m', 'recency_days'
]

cat_cols = ['city', 'plan_id', 'payment_mode', 'auto_renew']

# Numeric preprocessing
num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical preprocessing
cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine both
preprocessor = ColumnTransformer([
    ('num', num_pipe, num_cols),
    ('cat', cat_pipe, cat_cols)
])

# Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train_clean)

# Transform validation and test data
X_val_processed = preprocessor.transform(X_val_clean)
X_test_processed = preprocessor.transform(X_test_clean)

# Check results
print("Output columns:", len(preprocessor.get_feature_names_out()))

print("Median age:",
      preprocessor.named_transformers_['num']
      .named_steps['imputer'].statistics_[1])

print("Mean tenure:",
      preprocessor.named_transformers_['num']
      .named_steps['scaler'].mean_[0])

print("Missing values:",
      np.isnan(X_train_processed.data).sum()
      if hasattr(X_train_processed, 'data')
      and hasattr(X_train_processed, 'tocsr')
      else np.isnan(X_train_processed).sum())


from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_clean, y_train)

base_pred = baseline.predict(X_val_clean)

print("BASELINE")
print("Accuracy:", accuracy_score(y_val, base_pred))
print("F1:", f1_score(y_val, base_pred))

#Logistic model

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.base import clone

log_model = Pipeline([
    ('preprocessor', clone(preprocessor)),
    ('model', LogisticRegression(max_iter=1000))
])

log_model.fit(X_train_clean, y_train)

log_pred = log_model.predict(X_val_clean)

print("\nLOGISTIC REGRESSION")
print("Accuracy:", accuracy_score(y_val, log_pred))
print("Precision:", precision_score(y_val, log_pred))
print("Recall:", recall_score(y_val, log_pred))
print("F1:", f1_score(y_val, log_pred))


from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Decision Tree
tree_model = Pipeline([
    ('preprocessor', clone(preprocessor)),
    ('model', DecisionTreeClassifier(random_state=42))
])

tree_model.fit(X_train_clean, y_train)

tree_train_pred = tree_model.predict(X_train_clean)
tree_val_pred = tree_model.predict(X_val_clean)

print("\nDECISION TREE")
print("Training Accuracy:", accuracy_score(y_train, tree_train_pred))
print("Validation F1:", f1_score(y_val, tree_val_pred))

# Random Forest
rf_model = Pipeline([
    ('preprocessor', clone(preprocessor)),
    ('model', RandomForestClassifier(
        n_estimators=100, random_state=42
    ))
])

rf_model.fit(X_train_clean, y_train)

rf_train_pred = rf_model.predict(X_train_clean)
rf_val_pred = rf_model.predict(X_val_clean)

print("\nRANDOM FOREST")
print("Training Accuracy:", accuracy_score(y_train, rf_train_pred))
print("Validation F1:", f1_score(y_val, rf_val_pred))


print("\nDECISION TREE DEPTH EXPERIMENT")

for depth in range(1, 11):

    model = Pipeline([
        ('preprocessor', clone(preprocessor)),
        ('model', DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train_clean, y_train)

    train_pred = model.predict(X_train_clean)
    val_pred = model.predict(X_val_clean)

    train_acc = accuracy_score(y_train, train_pred)
    val_f1 = f1_score(y_val, val_pred)

    print(
        "Depth:", depth,
        "Training Accuracy:", round(train_acc, 3),
        "Validation F1:", round(val_f1, 3)
    )


from sklearn.model_selection import GridSearchCV, StratifiedKFold

# 5-fold cross validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# LOGISTIC REGRESSION GRID SEARCH
log_pipeline = Pipeline([
    ('preprocessor', clone(preprocessor)),
    ('model', LogisticRegression(max_iter=1000))
])

log_params = {
    'model__C': [0.01, 0.1, 1, 10, 100]
}

log_search = GridSearchCV(
    log_pipeline,
    log_params,
    scoring='f1',
    cv=cv,
    n_jobs=-1
)

log_search.fit(X_train_clean, y_train)

print("\nLOGISTIC REGRESSION TUNING")
print("Combinations:", len(log_params['model__C']))
print("Model fits:", len(log_params['model__C']) * 5)
print("Best parameters:", log_search.best_params_)
print("Best CV F1:", log_search.best_score_)
print("F1 Standard Deviation:",
      log_search.cv_results_['std_test_score'][log_search.best_index_])

# RANDOM FOREST GRID SEARCH
rf_pipeline = Pipeline([
    ('preprocessor', clone(preprocessor)),
    ('model', RandomForestClassifier(random_state=42))
])

rf_params = {
    'model__n_estimators': [50, 100, 150],
    'model__max_depth': [3, 4, 5, 6, 8],
    'model__max_features': [3, 4, 5]
}

rf_search = GridSearchCV(
    rf_pipeline,
    rf_params,
    scoring='f1',
    cv=cv,
    n_jobs=-1
)

rf_search.fit(X_train_clean, y_train)

print("\nRANDOM FOREST TUNING")
print("Combinations:", 3 * 5 * 3)
print("Model fits:", 3 * 5 * 3 * 5)
print("Best parameters:", rf_search.best_params_)
print("Best CV F1:", rf_search.best_score_)
print("F1 Standard Deviation:",
      rf_search.cv_results_['std_test_score'][rf_search.best_index_])


import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# Get the best models from Step 5
best_log = log_search.best_estimator_
best_rf = rf_search.best_estimator_

# Remove leakage columns from test data
X_test_clean = X_test.drop(columns=leak_cols)

# Get churn probabilities on validation data
log_probs = best_log.predict_proba(X_val_clean)[:, 1]
rf_probs = best_rf.predict_proba(X_val_clean)[:, 1]

# Threshold selection function
def find_best_threshold(y_true, probabilities):

    best_cost = float('inf')
    best_threshold = 0

    for threshold in np.arange(0.10, 0.91, 0.05):

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()

        cost = (fn * 1200) + (fp * 300)

        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold

    return best_threshold, best_cost

# Find cheapest thresholds using validation data
log_threshold, log_cost = find_best_threshold(y_val, log_probs)
rf_threshold, rf_cost = find_best_threshold(y_val, rf_probs)

print("VALIDATION RESULTS")
print("Logistic Regression:", log_threshold, log_cost)
print("Random Forest:", rf_threshold, rf_cost)

# Final evaluation on test data
models = {
    "Logistic Regression": (best_log, log_threshold),
    "Random Forest": (best_rf, rf_threshold)
}

for name, (model, threshold) in models.items():

    probabilities = model.predict_proba(X_test_clean)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    total_cost = (fn * 1200) + (fp * 300)

    print("\n", name)
    print("Threshold:", threshold)
    print("TN, FP, FN, TP:", tn, fp, fn, tp)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print("Total Cost:", total_cost)


# STEP 7(a): EXPLAIN THE MODEL

import numpy as np

# Best Random Forest model
best_rf = rf_search.best_estimator_

# Get feature names
feature_names = best_rf.named_steps['preprocessor'].get_feature_names_out()

# Random Forest feature importance
importance = best_rf.named_steps['model'].feature_importances_

feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': importance
}).sort_values(by='importance', ascending=False)

print("TOP 5 IMPORTANT FEATURES")
print(feature_importance.head(5))

# Logistic Regression coefficients
best_log = log_search.best_estimator_

coefficients = best_log.named_steps['model'].coef_[0]

log_features = best_log.named_steps['preprocessor'].get_feature_names_out()

coef_df = pd.DataFrame({
    'feature': log_features,
    'coefficient': coefficients
})

print("\nLOGISTIC REGRESSION COEFFICIENTS")
print(coef_df[coef_df['feature'].str.contains(
    'support_calls_90d|tenure_months|n_failed_6m'
)])


# STEP 7(b): SAVE THE MODEL

import joblib
import os

os.makedirs("outputs", exist_ok=True)

selected_model = rf_search.best_estimator_

# Original test predictions
original_pred = (
    selected_model.predict_proba(X_test_clean)[:, 1] >= 0.30
).astype(int)

# Save model
joblib.dump(selected_model, "outputs/churn_model.joblib")

# Reload model
loaded_model = joblib.load("outputs/churn_model.joblib")

# Reloaded predictions
loaded_pred = (
    loaded_model.predict_proba(X_test_clean)[:, 1] >= 0.30
).astype(int)

print("Predictions match:",
      np.array_equal(original_pred, loaded_pred))


# STEP 7(c): CREATE TEST SCORES CSV

probabilities = loaded_model.predict_proba(X_test_clean)[:, 1]

test_scores = pd.DataFrame({
    'subscriber_id': subs.loc[X_test_clean.index, 'subscriber_id'].values,
    'churn_probability': probabilities,
    'churned': (probabilities >= 0.30).astype(int)
})

test_scores.to_csv("outputs/test_scores.csv", index=False)

print(test_scores.head())
print("Total rows:", len(test_scores))
print("CSV saved successfully!")








