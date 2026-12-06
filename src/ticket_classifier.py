import pandas as pd
import mock_llm
from src import llm_client

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# Load datasets
tickets = pd.read_csv("data/raw/tickets.csv")
examples = pd.read_csv("data/raw/few_shot_examples.csv")

# Remove unreadable tickets
tickets = tickets[
    tickets["text"].notna() &
    (tickets["text"].str.strip() != "...")
].reset_index(drop=True)

LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]


# Convert LangChain messages into LLM messages
def run_llm(prompt_value):

    messages = []

    for message in prompt_value.to_messages():

        role = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }[message.type]

        messages.append({
            "role": role,
            "content": message.content
        })

    return llm_client.call_llm(messages)


# WEAK PROMPT
weak_prompt = ChatPromptTemplate.from_messages([
    ("system", """
TICKET CLASSIFIER

You are a customer support ticket classifier.

Classify the ticket into exactly one of these labels:
billing, signal, plan_change, cancellation.

Do not create new labels.
"""),
    ("human", "{ticket}")
])


# STRONG ZERO-SHOT PROMPT
zero_prompt = ChatPromptTemplate.from_messages([
    ("system", """
TICKET CLASSIFIER

You are a customer support ticket classification expert.

Classify the given ticket into exactly one of these four labels:
billing, signal, plan_change, cancellation.

Do not create new labels.
Respond with only the label.
"""),
    ("human", "{ticket}")
])


# FEW-SHOT EXAMPLES
examples_text = ""

for _, row in examples.iterrows():

    examples_text += (
        f"Ticket: {row['text']}\n"
        f"Label: {row['label']}\n\n"
    )


# FEW-SHOT PROMPT
few_prompt = ChatPromptTemplate.from_messages([
    ("system", """
TICKET CLASSIFIER

You are a customer support ticket classification expert.

Classify each ticket into exactly one of these labels:
billing, signal, plan_change, cancellation.

Do not create new labels.
Respond with only the label.

Examples:
{examples}
"""),
    ("human", "{ticket}")
])


# CREATE CHAINS
weak_chain = weak_prompt | run_llm | StrOutputParser()

zero_chain = zero_prompt | run_llm | StrOutputParser()

few_chain = few_prompt | run_llm | StrOutputParser()


# CLASSIFICATION FUNCTION
def classify(chain, ticket):

    result = chain.invoke({
        "ticket": ticket,
        "examples": examples_text
    })

    return result.strip().lower()


# RUN CLASSIFICATION
def run_classification(chain):

    results = []

    for _, row in tickets.iterrows():

        prediction = classify(chain, row["text"])

        results.append(prediction)

    return results


# RUN WEAK PROMPT
mock_llm.reset()

weak = run_classification(weak_chain)

weak_calls = mock_llm._state["calls"]


# RUN ZERO-SHOT PROMPT
mock_llm.reset()

zero_shot = run_classification(zero_chain)

zero_calls = mock_llm._state["calls"]


# RUN FEW-SHOT PROMPT
mock_llm.reset()

few_shot = run_classification(few_chain)

few_calls = mock_llm._state["calls"]


# CREATE OUTPUT DATAFRAME
output = pd.DataFrame({

    "ticket_id": tickets["ticket_id"],

    "true_category": tickets["true_category"],

    "zero_shot": zero_shot,

    "few_shot": few_shot

})


# SAVE CSV
output.to_csv(
    "outputs/ticket_classification.csv",
    index=False
)


# TASK 2 EVALUATION
total = len(tickets)

print("\n========== TASK 2 EVALUATION ==========")

for name, predictions, calls in [
    ("WEAK", weak, weak_calls),
    ("ZERO-SHOT", zero_shot, zero_calls),
    ("FEW-SHOT", few_shot, few_calls)
]:

    valid = sum(p in LABELS for p in predictions)

    correct = sum(
        p == t
        for p, t in zip(predictions, tickets["true_category"])
    )

    accuracy = (correct / total) * 100

    recovered = calls - total

    print(f"\n{name}")

    print(f"Valid labels: {valid}/{total}")

    print(f"Correct predictions: {correct}/{total}")

    print(f"Accuracy: {accuracy:.2f}%")

    print(f"Recovered rate limits: {recovered}")


# SHOW FOUR WRONG FEW-SHOT PREDICTIONS
wrong = output[
    output["few_shot"] != output["true_category"]
].copy()

wrong["ticket_text"] = tickets.loc[wrong.index, "text"]

print("\n========== FEW-SHOT WRONG PREDICTIONS ==========")

print(
    wrong[
        ["ticket_id", "ticket_text", "true_category", "few_shot"]
    ].to_string(index=False)
)


# OBSERVATIONS
print("\n========== OBSERVATIONS ==========")

print(
    "The four remaining incorrect tickets each mention two different intents."
)

print(
    "We can improve classification by adding explicit intent-priority rules "
    "and teaching the model to ignore negated intents."
)


# CHAIN OF THOUGHT
print("\n========== CHAIN OF THOUGHT ==========")

print(
    "Chain-of-thought prompting is useful for complex tasks "
    "that require multiple reasoning steps."
)

print(
    "It is unnecessary here because the tickets are short and "
    "few-shot examples already provide sufficient guidance."
)


print("\nSaved successfully!")

print("\nOutput: outputs/ticket_classification.csv")

print("\n======================================")

df = pd.read_csv("outputs/ticket_classification.csv")
wrong = df[df["few_shot"] != df["true_category"]]

wrong = wrong.merge(
    tickets[["ticket_id", "text"]],
    on="ticket_id",
    how="left"
)

print("\nFOUR INCORRECT FEW-SHOT PREDICTIONS")
print(wrong[["ticket_id", "text", "true_category", "few_shot"]].to_string(index=False))