
import os
import json
import time
import sqlite3
from pathlib import Path
from collections import Counter
from typing import Literal

import pandas as pd
import numpy as np
import joblib
import chromadb
import mock_llm

from chromadb.utils import embedding_functions
from pydantic import BaseModel

from features import build_features
# PATHS AND SETTINGS
DB_PATH = "data/tataplay.db"

PRIORITY_PATH = "outputs/retention_priority.csv"
MODEL_PATH = "outputs/churn_model.joblib"
SEGMENTS_PATH = "outputs/segments.csv"

POLICY_FOLDER = Path("data/policies")
OUTPUT_PATH = Path("outputs/retention_briefs.jsonl")

START_DATE = "2025-10-01"
SNAPSHOT_DATE = "2026-03-31"

BASE_DELAY = 0.05
EXPECTED_BRIEFS = 15

# PYDANTIC MODEL
class RetentionBrief(BaseModel):

    subscriber_id: str

    risk_band: Literal["High", "Medium", "Low"]

    recommended_action: str

    policy_source: str

# ============================================================
# READ SUBSCRIBER FACTS USING SQL
# ============================================================

def get_subscriber_facts(subscriber_id):

    subscriber_id = str(subscriber_id).strip()

    if not subscriber_id:
        raise ValueError("Invalid subscriber ID")

    conn = sqlite3.connect(DB_PATH)

    try:

        query = """
        SELECT
            s.tenure_months,

            COALESCE(
                SUM(
                    CASE
                        WHEN LOWER(TRIM(r.status)) = 'failed'
                        THEN 1
                        ELSE 0
                    END
                ),
                0
            ) AS failed_recharges_6m

        FROM subscribers s

        LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id

            AND r.recharge_date >= ?

            AND r.recharge_date <= ?

        WHERE s.subscriber_id = ?

        GROUP BY s.subscriber_id

        LIMIT 1
        """

        result = pd.read_sql_query(
            query,
            conn,
            params=(
                START_DATE,
                SNAPSHOT_DATE,
                subscriber_id
            )
        )

    finally:
        conn.close()

    if result.empty:
        raise ValueError(
            f"Subscriber not found: {subscriber_id}"
        )

    tenure = result.iloc[0]["tenure_months"]

    failed = result.iloc[0]["failed_recharges_6m"]

    if pd.isna(tenure):
        raise ValueError("Missing tenure_months")

    tenure = int(tenure)
    failed = int(failed)

    return tenure, failed

# READ SEGMENT NAME
def load_segments():

    df = pd.read_csv(SEGMENTS_PATH)

    df.columns = df.columns.str.strip()

    if "subscriber_id" not in df.columns:
        raise ValueError(
            "segments.csv must contain subscriber_id"
        )

    possible_columns = [
        "segment_name",
        "segment",
        "segment_label",
        "cluster_name",
        "cluster",
        "segment_id"
    ]

    segment_column = next(
        (
            col for col in possible_columns
            if col in df.columns
        ),
        None
    )

    if segment_column is None:
        raise ValueError(
            "Could not find segment name column in segments.csv"
        )

    df["subscriber_id"] = (
        df["subscriber_id"].astype(str).str.strip()
    )

    return dict(
        zip(
            df["subscriber_id"],
            df[segment_column].fillna("Unknown").astype(str)
        )
    )

# BUILD POLICY CHUNKS
def chunk_text(text, size=400, overlap=60):

    chunks = []

    start = 0

    while start < len(text):

        chunk = text[start:start + size]

        if chunk.strip():
            chunks.append(chunk)

        start += size - overlap

    return chunks

# CREATE POLICY VECTOR DATABASE
def create_policy_collection():

    all_chunks = []

    for file in sorted(POLICY_FOLDER.glob("*.txt")):

        text = file.read_text(encoding="utf-8")

        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):

            all_chunks.append({
                "id": f"{file.stem}_{i}",
                "source": file.name,
                "chunk": chunk
            })

    if not all_chunks:
        raise RuntimeError("No policy chunks found")

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    client = chromadb.Client()

    try:
        client.delete_collection("policy_chunks")
    except Exception:
        pass

    collection = client.create_collection(
        name="policy_chunks",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function
    )

    collection.add(
        ids=[item["id"] for item in all_chunks],

        documents=[
            item["chunk"] for item in all_chunks
        ],

        metadatas=[
            {"source": item["source"]}
            for item in all_chunks
        ]
    )

    print("Policy chunks stored:", collection.count())

    return collection
# RETRIEVE TOP 3 POLICY CHUNks
def retrieve_policy(collection, query, k=3):

    results = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count())
    )

    retrieved = []

    for i in range(len(results["ids"][0])):

        retrieved.append({

            "id": results["ids"][0][i],

            "source": results["metadatas"][0][i]["source"],

            "similarity": (
                1 - results["distances"][0][i]
            ),

            "text": results["documents"][0][i]
        })

    return retrieved

# LLM CLIENT WITH RATE-LIMIT RETRIES
def call_llm(messages, temperature=0.0, max_tokens=300):

    payload = {

        "model": "openai/gpt-4o-mini",

        "messages": messages,

        "temperature": temperature,

        "max_tokens": max_tokens
    }

    mode = os.getenv("LLM_MODE", "mock")

    if mode == "live":

        import requests

        url = "https://openrouter.ai/api/v1/chat/completions"

        token = os.getenv("OPENROUTER_API_KEY")

        if not token:
            raise RuntimeError("Missing API key")

        post = requests.post

    else:

        url = mock_llm.URL

        token = "test-token"

        post = mock_llm.post

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    for attempt in range(4):

        response = post(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:

            data = response.json()

            finish = data["choices"][0]["finish_reason"]

            if finish == "length":
                raise RuntimeError("LLM response truncated")

            return data["choices"][0]["message"]["content"]

        if response.status_code == 429:

            if attempt < 3:

                time.sleep(
                    BASE_DELAY * (2 ** attempt)
                )

                continue

        raise RuntimeError(
            f"LLM Error: {response.status_code} - {response.text}"
        )

    raise RuntimeError("Maximum retries exceeded")
# DETERMINE RISK BAND

def get_risk_band(probability):

    if probability >= 0.40:
        return "High"

    elif probability >= 0.20:
        return "Medium"

    return "Low"

# BUILD EXACT FACTS MESSAGE
def build_user_message(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    segment,
    retrieved
):

    context = "\n\n".join(

        f'[{item["source"]}]\n{item["text"]}'

        for item in retrieved
    )

    # IMPORTANT:
    # mock_llm.py reads subscriber_id using a line-based
    # regular expression. Keep this exact structure.

    user_message = f"""FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {int(tenure_months)}
failed_recharges_6m: {int(failed_recharges)}
segment: {segment}

POLICY CONTEXT:
{context}"""

    return user_message

# ============================================================
# VALIDATE RETENTION BRIEF
# ============================================================

def validate_brief(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    user_message,
    retrieved
):

    system_message = """
RETENTION BRIEF

You are a subscriber retention assistant.

Reply with exactly one JSON object.

Use only the supplied policy context.

Required JSON fields:

subscriber_id
risk_band
recommended_action
policy_source

Do not invent policy rules.

The policy source must be the actual policy filename.

Follow the retention offers policy exactly.
"""

    messages = [

        {
            "role": "system",
            "content": system_message
        },

        {
            "role": "user",
            "content": user_message
        }

    ]

    last_error = None

    for attempt in range(2):

        try:

            response = call_llm(messages)

            # Remove optional Markdown code fences.

            cleaned = response.strip()

            if cleaned.startswith("```"):

                cleaned = cleaned.replace(
                    "```json", ""
                ).replace("```", "").strip()

            data = json.loads(cleaned)

            # Pydantic validation

            brief = RetentionBrief.model_validate(data)

            # Consistency checks

            if brief.subscriber_id != subscriber_id:

                raise ValueError(
                    "Subscriber ID mismatch"
                )

            if brief.risk_band != risk_band:

                raise ValueError(
                    "Risk band mismatch"
                )

            if brief.policy_source != "retention_offers_policy.txt":

                raise ValueError(
                    "Incorrect policy source"
                )

            # Verify the action against the stated rule.

            if risk_band == "High" and failed_recharges >= 3:

                expected_action = (
                    "Offer an auto-renew setup call and "
                    "a 7 day grace extension."
                )

            elif risk_band == "High" and tenure_months >= 12:

                expected_action = (
                    "Offer a loyalty discount of 15 percent "
                    "on the next three recharges."
                )

            elif risk_band == "High":

                expected_action = (
                    "Offer a free add-on pack for 2 months."
                )

            else:

                expected_action = (
                    "No retention offer applies; "
                    "keep monitoring the account."
                )

            if brief.recommended_action != expected_action:

                raise ValueError(
                    "Recommended action does not follow policy"
                )

            # Ensure policy source is actually present
            # among the retrieved chunks.

            sources = [
                item["source"] for item in retrieved
            ]

            if brief.policy_source not in sources:

                raise ValueError(
                    "Policy source not retrieved"
                )

            return brief

        except Exception as error:

            last_error = error

            if attempt == 0:

                messages.append({
                    "role": "assistant",
                    "content": response if "response" in locals() else ""
                })

                messages.append({
                    "role": "user",
                    "content": (
                        user_message
                        + "\n\nPlease correct the JSON and "
                        "return exactly one valid JSON object."
                    )
                })

    raise RuntimeError(
        f"Could not validate brief for {subscriber_id}: {last_error}"
    )
# BUILD ONE SUBSCRIBER BRIEF
def build_brief(
    subscriber_id,
    model,
    priority_probability,
    segment,
    collection
):

    # Always convert to one scalar ID.

    if subscriber_id is None or pd.isna(subscriber_id):

        raise ValueError("Subscriber ID cannot be None")

    subscriber_id = str(subscriber_id).strip()

    if not subscriber_id:

        raise ValueError("Empty subscriber ID")

    print(f"\nProcessing: {subscriber_id}")

    # 1. SQL facts

    tenure_months, failed_recharges = (
        get_subscriber_facts(subscriber_id)
    )

    # 2. Build complete feature row using Part B function.

    feature_row = build_features(
        subscriber_id,
        db_path=DB_PATH
    )

    feature_row = feature_row.replace(
        {None: np.nan}
    )

    if feature_row.empty:

        raise ValueError("Feature row is empty")

    # 3. Re-score using saved model.

    model_probability = float(
        model.predict_proba(feature_row)[0, 1]
    )

    # 4. Compare probabilities to 4 decimal places.

    if round(model_probability, 4) != round(
        float(priority_probability), 4
    ):

        raise ValueError(
            f"Probability mismatch: CSV={priority_probability}, "
            f"Model={model_probability}"
        )

    churn_probability = model_probability
    # 5. Derive risk band.
    risk_band = get_risk_band(churn_probability)
    # 6. Build retrieval query.
    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    # 7. Retrieve top three chunks.

    retrieved = retrieve_policy(
        collection,
        query,
        k=3
    )

    if not retrieved:

        raise ValueError("No policy chunks retrieved")
    # 8. Build exact FACTS message.
    user_message = build_user_message(
        subscriber_id,
        risk_band,
        tenure_months,
        failed_recharges,
        segment,
        retrieved
    )

    # 9. Generate and validate Pydantic brief.
    brief = validate_brief(
        subscriber_id,
        risk_band,
        tenure_months,
        failed_recharges,
        user_message,
        retrieved
    )

    # 10. Return facts and validated result.

    return {

        "subscriber_id": subscriber_id,

        "churn_probability": round(
            churn_probability, 4
        ),

        "risk_band": risk_band,

        "tenure_months": tenure_months,

        "failed_recharges_6m": failed_recharges,

        "segment": segment,

        "brief": brief.model_dump()
    }
# MAIN EXECUTION
def run_copilot():

    print("\nRETENTION COPILOT STARTED")
    print("=" * 55)

    os.makedirs("outputs", exist_ok=True)

    # Load priority subscribers.

    priority_df = pd.read_csv(PRIORITY_PATH)

    priority_df.columns = (
        priority_df.columns.str.strip()
    )

    required = [
        "subscriber_id",
        "churn_probability"
    ]

    for column in required:

        if column not in priority_df.columns:

            raise ValueError(
                f"Missing column in retention_priority.csv: {column}"
            )

    priority_df = priority_df[required].copy()

    priority_df["subscriber_id"] = (
        priority_df["subscriber_id"]
        .astype(str)
        .str.strip()
    )

    if priority_df["subscriber_id"].eq("").any():

        raise ValueError("Empty subscriber ID in priority CSV")

    if priority_df["subscriber_id"].duplicated().any():

        raise ValueError("Duplicate subscriber IDs in priority CSV")

    if len(priority_df) != EXPECTED_BRIEFS:

        raise ValueError(
            f"Expected 15 subscribers, found {len(priority_df)}"
        )

    # Load saved model.

    model = joblib.load(MODEL_PATH)

    # Load segment information.

    segment_map = load_segments()
    collection = create_policy_collection()

    # Reset deterministic mock call counter.

    if os.getenv("LLM_MODE", "mock") == "mock":

        mock_llm.reset()

    valid_results = []
    errors = []

    # Process all 15 subscribers.

    for _, row in priority_df.iterrows():

        subscriber_id = row["subscriber_id"]

        try:

            if subscriber_id not in segment_map:

                raise ValueError(
                    f"Segment missing for {subscriber_id}"
                )

            segment = segment_map[subscriber_id]

            result = build_brief(
                subscriber_id=subscriber_id,
                model=model,
                priority_probability=row["churn_probability"],
                segment=segment,
                collection=collection
            )

            valid_results.append(result)

        except Exception as error:

            errors.append({

                "subscriber_id": subscriber_id,

                "error": str(error)

            })

            print(
                f"FAILED: {subscriber_id} - {error}"
            )

    # Save valid briefs as JSONL.

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        for result in valid_results:

            file.write(
                json.dumps(result, ensure_ascii=False)
                + "\n"
            )

    # Calculate counts.

    risk_counts = Counter(
        item["risk_band"]
        for item in valid_results
    )

    action_counts = Counter(
        item["brief"]["recommended_action"]
        for item in valid_results
    )

    print("\n" + "=" * 55)

    print("RETENTION COPILOT RESULTS")

    print("=" * 55)

    print("Valid briefs:", len(valid_results))

    print("Expected briefs:", EXPECTED_BRIEFS)

    print("Failed briefs:", len(errors))

    print("\nRISK BAND COUNTS")

    for band in ["High", "Medium", "Low"]:

        print(
            f"{band}: {risk_counts.get(band, 0)}"
        )

    print("\nRECOMMENDED ACTION COUNTS")

    for action, count in action_counts.items():

        print(f"{action}: {count}")

    print("\nSaved:", OUTPUT_PATH)

    if errors:

        print("\nERROR DETAILS")

        for error in errors:

            print(
                error["subscriber_id"],
                ":",
                error["error"]
            )

    if len(valid_results) == EXPECTED_BRIEFS:

        print("\nSUCCESS: ALL 15 BRIEFS VALIDATED!")

    else:

        print(
            f"\nINCOMPLETE: "
            f"{len(valid_results)}/{EXPECTED_BRIEFS} valid"
        )



if __name__ == "__main__":

    run_copilot()