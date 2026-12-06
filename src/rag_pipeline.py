
def chunk_text(text, size=400, overlap=60):
    chunks = []

    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size]
        chunks.append(chunk)

        start += size - overlap

    return chunks

from pathlib import Path

policy_folder = Path("data/policies")

all_chunks = []

for file in policy_folder.glob("*.txt"):
    text = file.read_text(encoding="utf-8")

    chunks = chunk_text(text)

    for i, chunk in enumerate(chunks):
        all_chunks.append({
            "id": f"{file.stem}_{i}",
            "source": file.name,
            "chunk": chunk
        })

    print(file.name, ":", len(chunks), "chunks")

print("\nTotal chunks:", len(all_chunks))

import chromadb
from chromadb.utils import embedding_functions
embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
client=chromadb.Client()
collection=client.create_collection(
    name="policy_chunks",
    metadata={"hnsw:space": "cosine"},
    embedding_function=embedding_function
)
collection.add(
    ids=[item["id"] for item in all_chunks],
    documents=[item["chunk"] for item in all_chunks],
    metadatas=[
        {"source": item["source"]}
        for item in all_chunks
    ]
)

print("Total stored chunks:", collection.count())
def retrieve(query, k=3):
    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved = []

    for i in range(len(results["ids"][0])):
        retrieved.append({
            "id": results["ids"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "similarity": 1 - results["distances"][0][i],
            "text": results["documents"][0][i]
        })

    return retrieved

import csv
import re
import mock_llm
from pathlib import Path

# Load evaluation questions
with open("data/raw/policy_eval.csv", newline="", encoding="utf-8") as f:
    questions = list(csv.DictReader(f))

policy_folder = Path("data/policies")
policy_files = sorted(policy_folder.glob("*.txt"))

stop_words = {word.lower() for word in mock_llm.STOP}

answerable = []
unanswerable = []

# Evaluate semantic retrieval
for row in questions:
    question = row["question"]
    expected = row["expected_file"]

    results = retrieve(question, k=3)

    top_sources = [r["source"] for r in results]
    top1_similarity = results[0]["similarity"]

    if expected:
        answerable.append({
            "expected": expected,
            "sources": top_sources,
            "similarity": top1_similarity
        })
    else:
        unanswerable.append(top1_similarity)

# Calculate semantic search accuracy
top3_correct = sum(
    r["expected"] in r["sources"] for r in answerable
)

top1_correct = sum(
    r["sources"][0] == r["expected"] for r in answerable
)

print("\nSEMANTIC SEARCH RESULTS")
print("Top-3 correct:", top3_correct, "/", len(answerable))
print("Top-1 correct:", top1_correct, "/", len(answerable))

# Similarity ranges
similarities = [r["similarity"] for r in answerable]

print("Answerable similarity range:",
      round(min(similarities), 3),
      "to", round(max(similarities), 3))

print("Unanswerable similarities:",
      [round(s, 3) for s in unanswerable])

# Keyword baseline
policy_words = {}

for file in policy_files:
    text = file.read_text(encoding="utf-8").lower()

    policy_words[file.name] = (
        set(re.findall(r"[a-z]+", text)) - stop_words
    )

keyword_correct = 0

for row in questions:
    expected = row["expected_file"]

    if not expected:
        continue

    question_words = (
        set(re.findall(r"[a-z]+", row["question"].lower()))
        - stop_words
    )

    scores = {
        name: len(question_words & words)
        for name, words in policy_words.items()
    }

    best_file = sorted(
        scores,
        key=lambda name: (-scores[name], name)
    )[0]

    if best_file == expected:
        keyword_correct += 1

print("\nKEYWORD BASELINE")
print("Top-1 correct:", keyword_correct, "/", len(answerable))

import mock_llm
import os
import csv
REJECTION_THRESHOLD = 0.319
def call_mock_llm(messages):

    payload = {
        "model": "mock-policy-model",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 300
    }

    for attempt in range(2):
        response = mock_llm.post(
            mock_llm.URL,
            headers={
                "Authorization": "Bearer test",
                "Content-Type": "application/json"
            },
            json=payload
        )

        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]

        if response.status_code != 429:
            raise RuntimeError(response.text)

    raise RuntimeError("Mock LLM rate limit retry failed")
def answer(question):

    retrieved = retrieve(question, k=3)

    if not retrieved:
        return "I don't have enough information to answer that."

    best_similarity = retrieved[0]["similarity"]

    if best_similarity < REJECTION_THRESHOLD:
        return "I don't have enough information to answer that."

    context = "\n\n".join(
        f'[{item["source"]}]\n{item["text"]}'
        for item in retrieved
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer using only the context below. "
                "If the context does not contain enough information, "
                "say that you do not have enough information."
            )
        },
        {
            "role": "user",
            "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"
        }
    ]

    return call_mock_llm(messages)
mock_llm.reset()

os.makedirs("outputs", exist_ok=True)

with open("data/raw/policy_eval.csv", newline="", encoding="utf-8") as f:
    questions = list(csv.DictReader(f))

results = []

for row in questions:

    question = row["question"]
    expected = row["expected_file"]

    retrieved = retrieve(question, k=3)

    top1 = retrieved[0] if retrieved else {}

    top3_sources = [item["source"] for item in retrieved]

    hit_at_3 = expected in top3_sources

    grounded_answer = answer(question)

    ungrounded_messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": question
        }
    ]

    ungrounded_answer = call_mock_llm(ungrounded_messages)

    results.append({
        "question": question,
        "expected_file": expected,
        "top1_source": top1.get("source", ""),
        "top1_similarity": top1.get("similarity", 0),
        "hit_at_3": hit_at_3,
        "grounded_answer": grounded_answer,
        "ungrounded_answer": ungrounded_answer
    })

with open("outputs/rag_eval.csv", "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(f, fieldnames=results[0].keys())

    writer.writeheader()
    writer.writerows(results)

print("Grounded and ungrounded evaluation completed!")
print("Total questions:", len(results))
print("Saved to outputs/rag_eval.csv")

# 4(e) CHUNK SIZE MATTERS

# Rebuild chunks with size=200 and overlap=30

all_chunks_200 = []

for file in sorted(policy_folder.glob("*.txt")):
    text = file.read_text(encoding="utf-8")

    chunks = chunk_text(text, size=200, overlap=30)

    for i, chunk in enumerate(chunks):
        all_chunks_200.append({
            "id": f"{file.stem}_{i}",
            "source": file.name,
            "chunk": chunk
        })

print("Total chunks (200/30):", len(all_chunks_200))

# Rebuild ChromaDB collection

client.delete_collection("policy_chunks")

collection = client.create_collection(
    name="policy_chunks",
    metadata={"hnsw:space": "cosine"},
    embedding_function=embedding_function
)

collection.add(
    ids=[item["id"] for item in all_chunks_200],
    documents=[item["chunk"] for item in all_chunks_200],
    metadatas=[
        {"source": item["source"]}
        for item in all_chunks_200
    ]
)

print("Total stored chunks:", collection.count())

# Evaluate smaller chunks

with open("data/raw/policy_eval.csv", newline="", encoding="utf-8") as f:
    questions = list(csv.DictReader(f))

answerable = [
    row for row in questions
    if row.get("expected_fact", "").strip()
]

top3_fact_count = 0
grounded_fact_count = 0

for row in answerable:

    question = row["question"]
    expected_fact = row["expected_fact"].strip().lower()

    retrieved = retrieve(question, k=3)

    top3_text = " ".join(
        item["text"] for item in retrieved
    ).lower()

    if expected_fact in top3_text:
        top3_fact_count += 1

    grounded = answer(question).lower()

    if expected_fact in grounded:
        grounded_fact_count += 1

print("\nCHUNK SIZE COMPARISON (200/30)")
print("Total chunks:", collection.count())

print(
    "Expected facts in top-3:",
    top3_fact_count, "/", len(answerable)
)

print(
    "Grounded answers containing expected fact:",
    grounded_fact_count, "/", len(answerable)
)