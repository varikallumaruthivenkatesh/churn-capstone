import os
import json
import pandas as pd
import mock_llm

from typing import Optional,Literal
from pydantic import BaseModel,Field,ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    StrOutputParser,
    PydanticOutputParser
)
from src.llm_client import call_llm

# 1. Pydantic model
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal[
        "billing", "signal", "plan_change",
        "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool

# 2. Manual validation examples
print("\nPYDANTIC VALIDATION TESTS")

valid = TicketRecord(
    category="billing",
    urgency="3",
    wants_refund=True
)
print("Converted urgency:", valid.urgency)

tests = [
    {"category": "billing", "urgency": 9, "wants_refund": False},
    {"category": "refund", "urgency": 3, "wants_refund": True}
]

for data in tests:
    try:
        TicketRecord(**data)
    except ValidationError as e:
        for err in e.errors():
            print("Field:", err["loc"][0],
                  "| Error:", err["type"])

# 3. Output parser and prompt
parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET EXTRACTOR\n"
        "Extract the ticket information accurately.\n"
        "{format_instructions}"
    ),
    ("human", "{ticket_text}")
]).partial(
    format_instructions=parser.get_format_instructions()
)

# 4. Convert prompt messages and call model
def run_model(prompt_value):
    messages = []

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for msg in prompt_value.to_messages():
        messages.append({
            "role": role_map[msg.type],
            "content": msg.content
        })

    return call_llm(messages)

chain = prompt | run_model | StrOutputParser()

# 5. Read all tickets
tickets = pd.read_csv("data/raw/tickets.csv")

mock_llm.reset()

os.makedirs("outputs", exist_ok=True)

results = []
first_success = 0
retry_success = 0
manual_review = 0
failure_types = {
    "invalid_json": 0,
    "schema_error": 0
}

rate_limits = 0
original_post = mock_llm.post

def count_rate_limits(*args, **kwargs):
    global rate_limits
    response = original_post(*args, **kwargs)

    if response.status_code == 429:
        rate_limits += 1

    return response

mock_llm.post = count_rate_limits

# 6. Extract with retry
with open(
    "outputs/ticket_extractions.jsonl",
    "w",
    encoding="utf-8"
) as file:

    for _, row in tickets.iterrows():

        ticket_id = row["ticket_id"]
        ticket_text = str(row["text"])

        messages = prompt.invoke({
            "ticket_text": ticket_text
        })

        raw = None
        record = None
        attempts = 0
        first_failed = False

        for attempt in range(3):
            attempts += 1

            try:
                if attempt == 0:
                    raw = chain.invoke({"ticket_text": ticket_text})
                else:
                    raw = call_llm(retry_messages)

                record = parser.parse(raw)

                if attempt == 0:
                    first_success += 1
                else:
                    retry_success += 1

                break

            except Exception as e:

                if attempt == 0:
                    first_failed = True

                    try:
                        json.loads(raw)
                        failure_types["schema_error"] += 1
                    except Exception:
                        failure_types["invalid_json"] += 1

                if attempt == 2:
                    manual_review += 1
                    break

                if attempt == 0:
                    retry_messages = []
                    role_map={
                        "system": "system",
                        "human": "user",
                        "ai": "assistant"
                    }

                    for msg in messages.to_messages():
                        retry_messages.append({
                            "role": role_map[msg.type],
                            "content": msg.content
                        })

                retry_messages.append({
                    "role": "assistant",
                    "content": raw
                })

                retry_messages.append({
                    "role": "user",
                    "content": "VALIDATION ERROR: " + str(e)
                })

        result = {
            "ticket_id": ticket_id,
            "status": (
                "manual_review" if record is None else "success"
            ),
            "attempts": attempts,
            "record": (
                record.model_dump() if record is not None else None
            )
        }

        results.append(result)
        file.write(json.dumps(result) + "\n")
valid_records = [
    r["record"] for r in results
    if r["record"] is not None
]

print("Wants refund:", sum(
    r["wants_refund"] for r in valid_records
))

print("Null subscriber IDs:", sum(
    r["subscriber_id"] is None for r in valid_records
))

# Restore original mock function
mock_llm.post = original_post

# 7. Print results
print("\nEXTRACTION SUMMARY")
print("Total tickets:", len(tickets))
print("Valid on first attempt:", first_success)
print("Valid after retry:", retry_success)
print("Manual review:", manual_review)

print("\nFIRST ATTEMPT FAILURES")
print("Invalid JSON:", failure_types["invalid_json"])
print("Schema errors:", failure_types["schema_error"])

print("\nRecovered rate limits:", rate_limits)
print("Output: outputs/ticket_extractions.jsonl")