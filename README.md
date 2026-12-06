# Churn Capstone Project

## Part A – Data Cleaning and SQL Analysis

### 1. Data Cleaning Summary

Cleaned datasets:
- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`
- `data/clean/plans.csv`

Recharge status counts:

| Status | Count |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |

Total successful recharge amount: INR 6,457,573.

Final recharge dataset shape: (12985, 6).

### 2. Missing Values

Missing values were not filled because replacing missing information with arbitrary values could introduce incorrect information and affect the accuracy of the analysis.

### 3. SQL Query Results

#### Q1 – Revenue by Plan

| Plan | SUM(amount_inr) | AVG(amount_inr) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

The result was also verified using Pandas groupby.

#### Q2 – Subscribers Who Never Successfully Recharged

- Total subscribers: 76
- Subscribers with tenure_months = 0: 68

LEFT JOIN was used to retain subscribers without successful recharges.

#### Q3 – Ranking Within a City

Number of subscribers with RANK() = 1:

| City | Count |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata's first four rows:

| Subscriber ID | Total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

RANK() is used to identify the top spenders because it gives equal ranks to tied subscribers.

#### Q4 – Running Total

Subscriber ID: TP00010

A running total was calculated using:

SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id).

Expected result:
- Number of rows: 5
- Final running total: INR 2,490

### 4. Database

Created SQLite database:

`data/tataplay.db`

Tables:
- subscribers
- recharges
- plans

All four SQL queries are stored in `sql/queries.sql`.

### 5. Final Verification

The following files were verified:

- data/clean/subscribers.csv
- data/clean/recharges.csv
- data/clean/plans.csv
- data/tataplay.db
- sql/queries.sql
- README.md

## Part B – Churn Prediction

### 1. Problem Framing

| Question | Answer |
|---|---|
| What decision will the prediction drive? | Identify subscribers likely to cancel in April 2026 so the retention team can take preventive action. |
| Who acts on the prediction? | The retention desk. |
| What will they do differently? | Contact high-risk subscribers and offer suitable retention deals before cancellation. |
| What is the target column? | `churned` |
| What type of target is it? | Binary categorical target (0 = stayed, 1 = churned). |

### Cost of Wrong Predictions

- Missing a subscriber who later churns (False Negative): INR 1,200 lost revenue.
- Offering a retention deal to a subscriber who would have stayed (False Positive): INR 300 unnecessary cost.

### Class Balance

- Total subscribers: 2,400
- Churned subscribers: 514
- Churn rate: 21.42%
- Non-churned subscribers: 1,886
- Non-churn rate: 78.58%
## Data leakage
Data leakage occurs when the model uses information that is not available at prediction time. It produces artificially high accuracy and F1 scores, so the model performs poorly in real-world predictions.

## Overfitting explanation

As tree depth increases, training accuracy increases because the model learns more details from training data. However, validation performance decreases at higher depths because the model memorizes training data instead of learning general patterns. This is called overfitting.

Logistic Regression is more consistent across folds because its standard deviation (0.035) is lower than Random Forest (0.060). Lower variation indicates more stable performance across different training and validation folds.
## Data Leakage Prevention

- The imputer, scaler and encoder were fitted using training data only.
- Validation data was used for model selection and threshold tuning.
- Test data was used only for final model evaluation.
- No preprocessing or threshold tuning was performed using test data.

### Data Split Order

1. Training Set – Model training and preprocessing.
2. Validation Set – Model selection and threshold selection.
3. Test Set – Final performance evaluation.

The selected Random Forest pipeline was saved using Joblib and successfully reloaded with identical test predictions.
### K-Means Clustering 

As the number of clusters (K) increases, inertia decreases because each data point gets closer to its cluster centroid. Therefore, K=8 has lower inertia than K=2, but lower inertia alone does not mean better clustering.

K=2 has the highest silhouette score (0.420), indicating better cluster separation and cohesion. However, silhouette score alone cannot determine the best K because business interpretability and the elbow method must also be considered. Therefore, K=3, K=4 and K=5 are compared to select the final K.

## Step 3: Collinearity and Spend Model with Ridge and Lasso

### 3(a) Correlation Analysis

A correlation matrix was calculated for the four viewing-related features to identify multicollinearity.

The highly correlated feature pairs with absolute correlation above 0.9 were:

- hours_watched_per_week and hd_hours_per_week: 0.979
- hours_watched_per_week and sports_hours_per_week: 0.947
- hours_watched_per_week and channels_watched: 0.938
- hd_hours_per_week and sports_hours_per_week: 0.927
- hd_hours_per_week and channels_watched: 0.921

These high correlations indicate that some features contain overlapping information.

### 3(b) Regression Model Comparison

Three regression models were trained to predict next_cycle_recharge_inr using active subscribers only.

The models used StandardScaler for preprocessing and were evaluated using 5-fold GridSearchCV.

The models compared were:
1. Linear Regression
2. Ridge Regression
3. Lasso Regression

Ridge and Lasso used GridSearchCV to select the best alpha value.

The models were evaluated using cross-validation R², test R², MAE and RMSE.

### 3(c) Lasso Feature Selection

Lasso Regression performs feature selection by shrinking less important coefficients towards zero.

The reference zero-coefficient features were tenure_months, hours_watched_per_week and channels_watched.

When features are highly correlated, they contain similar information. Lasso can remove redundant features by assigning some coefficients exactly zero, resulting in a simpler model.

### 3(d) Stability Experiment

Five random 80% subsamples of the training data were used to compare Linear Regression and Ridge Regression with alpha=30.

The coefficient of hours_watched_per_week was recorded for each fit, and population standard deviation was calculated using np.std with ddof=0.

Reference results:
- Linear Regression: approximately 1.95
- Ridge Regression: approximately 0.90

Ridge Regression has lower coefficient variation than Linear Regression. This shows that Ridge regularisation improves coefficient stability when features are correlated.

### Step 4: Revenue at Risk

The best Ridge Regression pipeline was used to predict next-cycle recharge for all 480 test subscribers, including subscribers who churned.

Revenue at risk was calculated using:

`revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr`

The subscribers were sorted in descending order based on revenue at risk, and the top 15 subscribers were selected.

The results were saved in `outputs/retention_priority.csv` with the following columns:

- subscriber_id
- churn_probability
- predicted_next_recharge_inr
- revenue_at_risk_inr
- segment_name
- churned

The total revenue at risk and the number of subscribers who actually churned were calculated from the selected 15 subscribers.

This priority list is generated from test-set subscribers whose actual churn outcomes are already known. Therefore, it demonstrates the revenue-at-risk calculation method and is not a forward-looking evaluation.

# prompt classification
The four misclassified tickets contain two different intents in the same message. The model gets confused between billing and plan changes, and between cancellation and signal issues.

To improve the results, I would instruct the model to identify the customer's main intent and add more few-shot examples containing multiple intents
# RAG Policy Assistant
# Task 4(b) – Embedding and Storage

## Embedding Function Used

We used `embedding_functions.SentenceTransformerEmbeddingFunction()` with the model `all-MiniLM-L6-v2`.

## Vector Database
- Database: ChromaDB
- Client: `chromadb.Client()` (in-memory)
- Collection: `policy_chunks`
- Distance Metric: Cosine
- Similarity Calculation: `1 - distance`

## Storage Details
- Total chunks stored: 13
- Each chunk has a unique ID.
- Metadata contains source filename.
- Chunk text is stored as the document.

## Result
Successfully generated embeddings and stored all 13 policy chunks in ChromaDB.
### 4(C) – Semantic Search vs Keyword Search

Semantic search performs better than keyword search because it understands the meaning and context of a question instead of matching only common words. Keyword search depends on shared words, so it may fail when the question uses different words with the same meaning.

Among the four unanswerable questions, the similarity score **0.304** is closest to being mistaken for an answerable question because it is very close to the lowest answerable similarity score of 0.334.
### 4(d) Calibrate and Ground

The rejection threshold was selected as 0.319, the midpoint between the lowest answerable similarity (0.334) and the highest unanswerable similarity (0.304). If the best similarity is below this threshold, the system returns exactly "I don't have enough information to answer that." Otherwise, it sends the top three retrieved chunks to the POLICY ASSISTANT using a grounded prompt.

The margin between the two similarity ranges is very small (0.03), so a different embedding build could change the result for borderline questions. Therefore, the threshold is useful but not perfectly reliable, and any result that changes should be reported honestly.

Grounded answers use retrieved policy context, whereas ungrounded answers do not use policy context. The evaluation of all 16 questions is saved in `outputs/rag_eval.csv`.
### 4(e) Chunk Size Matters

The collection was rebuilt using a smaller chunk size of 200 characters and an overlap of 30 characters. This produced 25 chunks. For the 12 answerable questions, the expected fact appeared in the top-3 retrieved chunks for 11 questions, while 8 grounded answers contained the expected fact.

Smaller chunks can lose important surrounding context because related information may be separated across different chunks. As a result, even when the correct fact is retrieved, the model may not receive enough context to generate a complete and accurate answer.
## Part D – Task 5: Retention Copilot

### Overview
The Retention Copilot generates personalized retention recommendations for 15 subscribers from the retention priority list. It combines subscriber information, churn predictions, risk classification, policy retrieval and Pydantic validation.

### Implementation
1. Reads the 15 subscriber IDs from `outputs/retention_priority.csv`.
2. Retrieves subscriber tenure and failed recharge information from the SQLite database using SQL.
3. Builds the subscriber feature row using the shared feature-building function from `features.py`.
4. Re-scores subscribers using the saved churn model (`outputs/churn_model.joblib`).
5. Assigns risk bands using the following thresholds:

| Churn probability | Risk band |
|---|---|
| >= 0.40 | High |
| >= 0.20 and < 0.40 | Medium |
| < 0.20 | Low |

6. Retrieves the top 3 relevant policy chunks using the risk band, tenure and failed recharge information.
7. Sends subscriber facts and retrieved policy context to the mock LLM.
8. Validates the generated JSON response using the Pydantic `RetentionBrief` model.
9. Saves the subscriber facts and validated brief to `outputs/retention_briefs.jsonl`.

### Execution Results

| Metric | Actual result |
|---|---:|
| Expected briefs | 15 |
| Valid briefs | 15 |
| Failed briefs | 0 |
| High-risk subscribers | 14 |
| Medium-risk subscribers | 1 |
| Low-risk subscribers | 0 |

### Retention Offer Policy

| Condition | Recommended action |
|---|---|
| High risk and 3 or more failed recharges | Auto-renew setup call and 7-day grace extension |
| High risk and tenure of at least 12 months | 15% loyalty discount on the next three recharges |
| High risk and tenure below 12 months | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer; continue monitoring |

The retention policy is retrieved from `retention_offers_policy.txt`. The policy also specifies offer eligibility restrictions, including the 180-day previous-offer restriction.

### Limitations and Next Steps

1. The project uses synthetic subscriber data rather than real customer records.
2. The analysis uses a fixed observation window ending on 31 March 2026.
3. The LLM is a deterministic mock implementation rather than a production hosted language model.
4. Retrieval quality depends on the available policy documents, chunking strategy and retrieval threshold.

### Conclusion
The Retention Copilot successfully generated and validated all 15 subscriber retention briefs. All generated briefs passed the Pydantic validation and consistency checks, with zero failed records.

### Final Verification – Task 5

- Total subscribers processed: 15
- Valid retention briefs: 15
- Failed briefs: 0
- Threshold validation errors: 0

#### Risk Band Thresholds

| Risk Band | Churn Probability |
|---|---|
| High | >= 0.40 |
| Medium | >= 0.20 and < 0.40 |
| Low | < 0.20 |

Risk band counts and recommended action counts are
generated dynamically based on the trained model.

All retention briefs are validated using Pydantic.
The generated JSONL file is:
outputs/retention_briefs.jsonl
