# %%
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(r"D:\Masai\capstone project")

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

import mock_llm


MODEL_NAME = "openai/gpt-4o-mini"


def call_llm(
    messages,
    max_tokens=300,
    url=mock_llm.URL,
    headers=None
):
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens
    }

    if headers is None:
        headers = {
            "Authorization": "Bearer test-token",
            "Content-Type": "application/json"
        }

    retry_count = 0

    while retry_count <= 3:
        response = mock_llm.post(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            response_body = response.json()
            choice = response_body["choices"][0]

            if choice["finish_reason"] == "length":
                print(
                    "Warning: response stopped because of token limit"
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_count == 3:
                raise RuntimeError(
                    "Rate limit continued after 3 retries"
                )

            wait_seconds = 0.05 * (2 ** retry_count)
            time.sleep(wait_seconds)

            retry_count += 1
            continue

        if response.status_code in [400, 401, 404]:
            error_message = response.json()["error"]["message"]

            raise RuntimeError(
                f"LLM request failed with status "
                f"{response.status_code}: {error_message}"
            )

        raise RuntimeError(
            f"Unexpected response status: "
            f"{response.status_code}"
        )

# %%
# Required Task 1 demonstrations

messages = [
    {
        "role": "user",
        "content": "Hello"
    }
]


print("\n1. Missing authorization header")

try:
    call_llm(
        messages,
        headers={}
    )
except RuntimeError as error:
    print(error)


print("\n2. Wrong URL")

try:
    call_llm(
        messages,
        url="https://wrong-url.example.com"
    )
except RuntimeError as error:
    print(error)


print("\n3. Token limit")

mock_llm.reset()

short_response = call_llm(
    messages,
    max_tokens=3
)

print("Response:", short_response)


print("\n4. Memory test")

mock_llm.reset()

memory_messages = [
    {
        "role": "user",
        "content": "My name is Vinay."
    },
    {
        "role": "user",
        "content": "What is my name?"
    }
]

print(call_llm(memory_messages))


print("\n5. Rate-limit retry test")

mock_llm.reset()

successful_calls = 0

for call_number in range(30):
    call_llm(messages)
    successful_calls += 1

print(
    "Successful logical calls:",
    successful_calls
)

print(
    "Underlying mock calls:",
    mock_llm._state["calls"]
)
# %%Part d: task 2: promptd and few-shot classification
#prompt setup
import pandas as pd

tickets_df = pd.read_csv(
    r"D:\Masai\capstone project\data\clean\tickets.csv"
)

print(tickets_df.columns.tolist())

few_shot_df = pd.read_csv(
    r"D:\Masai\capstone project\data\clean\few_shot_examples.csv"
)

valid_labels = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]

weak_system_prompt = """
TICKET CLASSIFIER

Classify the customer ticket.
"""

strong_system_prompt = """
TICKET CLASSIFIER

You are a customer-support ticket classifier.

Classify the ticket into exactly one of these labels:
billing, signal, plan_change, cancellation.

Reply with only the label.
Do not explain your answer.
"""

few_shot_text = ""

for _, example in few_shot_df.iterrows():
    few_shot_text += (
        f"Ticket: {example['text']}\n"
        f"Label: {example['label']}\n\n"
    )


few_shot_system_prompt = (
    strong_system_prompt
    + "\nHere are labelled examples:\n\n"
    + few_shot_text
)

print("TICKET CLASSIFIER" in weak_system_prompt)
print("TICKET CLASSIFIER" in strong_system_prompt)
print("TICKET CLASSIFIER" in few_shot_system_prompt)

print("Weak prompt created")
print("strong zero-shot prompt created")
print("Few-shot prompt created")
print("Few-shot examples:",len(few_shot_df))


# %%
mock_llm.reset()

valid_tickets = tickets_df[
    tickets_df["text"].notna()
    & (tickets_df["text"].astype(str).str.strip() != "...")
].copy()

one_ticket = valid_tickets.iloc[0]

ticket_text = one_ticket["text"]

print("Ticket:")
print(ticket_text)

print("\nWeak prompt result")

weak_result = call_llm([
    {
        "role":"system",
        "content":weak_system_prompt
    },
    {
        "role":"user",
        "content": ticket_text
    }
])

print(weak_result)
print("\nStrong zero-shot result")

zero_shot_result = call_llm([
    {
        "role": "system",
        "content": strong_system_prompt
    },
    {
        "role": "user",
        "content": ticket_text
    }
])

print(zero_shot_result)


print("\nFew-shot result")

few_shot_result = call_llm([
    {
        "role": "system",
        "content": few_shot_system_prompt
    },
    {
        "role": "user",
        "content": ticket_text
    }
])

print(few_shot_result)
# %%

#evaluate all tickets

valid_tickers = tickets_df[ tickets_df["text"].notna()
    & (tickets_df["text"].astype(str).str.strip() != "...")].copy()

def classify_all_tickets(system_prompt):
    mock_llm.reset()

    predictions = []

    for _, ticket in valid_tickets.iterrows():
        prediction = call_llm([
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role":"user",
                "content":ticket["text"]
            }
        ])

        predictions.append(prediction)

    return predictions

def evaluate_predictions(predictions):
    valid_prediction_count = sum( prediction in valid_labels for prediction in predictions)

    correct_count = sum( prediction == actual for prediction, actual in zip(predictions, valid_tickets["true_category"]))

    return valid_prediction_count, correct_count



weak_predictions = classify_all_tickets(weak_system_prompt)

zero_shot_predictions = classify_all_tickets(strong_system_prompt)

few_shot_predictions = classify_all_tickets(few_shot_system_prompt)

weak_valid, weak_correct = evaluate_predictions( weak_predictions)

zero_shot_valid, zero_shot_correct = evaluate_predictions(zero_shot_predictions)

few_shot_valid, few_shot_correct = evaluate_predictions(few_shot_predictions)


print("\nPrompt evaluation results")
print(
    "Weak:",weak_valid,
    "valid,",weak_correct,
    "correct"
)
print(
    "Zero-shot:",
    zero_shot_valid,
    "valid,",
    zero_shot_correct,
    "correct"
)
print(
    "Few-shot:",
    few_shot_valid,
    "valid,",
    few_shot_correct,
    "correct"
)

# %% part d : task 3: validated extraction
from typing import Literal

from pydantic import BaseModel, Field

class TicketRecord(BaseModel):
    subscriber_id:str | None = None

    category: Literal[ "billing","signal","plan_change","cancellation","other"]

    urgency: int = Field( ge=1, le=5)

    wants_refund : bool
print("\n1. String urgency becomes integer")

valid_record = TicketRecord(
    subscriber_id="TP00001",
    category="billing",
    urgency="3",
    wants_refund=False
)

print(valid_record)
print(type(valid_record.urgency))


print("\n2. Invalid urgency")

try:
    TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency=9,
        wants_refund=False
    )
except Exception as error:
    print(type(error).__name__)
    print(error)


print("\n3. Invalid category")

try:
    TicketRecord(
        subscriber_id="TP00001",
        category="refund",
        urgency=3,
        wants_refund=False
    )
except Exception as error:
    print(type(error).__name__)
    print(error)
# %%

import json
from pydantic import ValidationError

extractor_System_prompt = """
TICKET EXTRACTOR

Extract the ticket into JSON with exactly these fields:

subscriber_id
category
urgency
wants_refund

category must be one of:
billing, signal, plan_change, cancellation, other

urgency must be an integer from 1 to 5.
wants_refund must be true or false.

Reply with JSON only.
"""

def extract_ticket(ticket_text):
    messages = [
        {
            "role":"system",
            "content": extractor_System_prompt
        },
        {
            "role":"user",
            "content":ticket_text
        }
    ]
    for attempt in range(3):
        response_text = call_llm(messages)
        try:
            record = TicketRecord.model_validate_json(response_text)

            return {"status":"valid",
                    "record":record.model_dump(),
                    "attempt":attempt+1
            }

        except (ValidationError, ValueError) as error:
            if attempt == 2:
                return {
                    "status": "manual_review",
                    "record": None,
                    "attempt": attempt + 1,
                    "error": str(error)
                }
            messages.append({
                "role":"user",
                "content":( "VALIDATION ERROR:\n"+str(error))
            })

mock_llm.reset()

test_ticket = (
    "Subscriber ID TP02169. "
    "Please cancel my subscription, "
    "I am shifting abroad. This is urgent."
)

result = extract_ticket(test_ticket)

print(result)
        
    
# %%
# Run extraction on all tickets

import json


mock_llm.reset()

extraction_results = []

for _, ticket in tickets_df.iterrows():
    result = extract_ticket(ticket["text"])

    output = {
        "ticket_id": ticket["ticket_id"],
        "subscriber_id": ticket["subscriber_id"],
        "text": ticket["text"],
        "status": result["status"],
        "attempts": result["attempt"]
    }

    if result["status"] == "valid":
        output.update(result["record"])
    else:
        output["error"] = result["error"]

    extraction_results.append(output)


first_attempt_count = sum(
    result["status"] == "valid"
    and result["attempts"] == 1
    for result in extraction_results
)

retry_success_count = sum(
    result["status"] == "valid"
    and result["attempts"] > 1
    for result in extraction_results
)

manual_review_count = sum(
    result["status"] == "manual_review"
    for result in extraction_results
)


print("Total tickets:", len(extraction_results))
print("Valid first attempt:", first_attempt_count)
print("Valid after retry:", retry_success_count)
print("Manual review:", manual_review_count)


with open(
    r"D:\Masai\capstone project\outputs\ticket_extractions.jsonl",
    "w",
    encoding="utf-8"
) as file:
    for result in extraction_results:
        file.write(
            json.dumps(result)
            + "\n"
        )
# %%
# Part D — Task 4: load and chunk policy documents

from pathlib import Path
import pandas as pd


POLICY_DIR = Path(
    r"D:\Masai\capstone project\data\policies"
)

policy_eval_df = pd.read_csv(
    r"D:\Masai\capstone project\data\clean\policy_eval.csv"
)


def create_chunks(text, chunk_size=400, overlap=60):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk.strip())

        start = end - overlap

    return chunks


policy_chunks = []

for policy_path in sorted(POLICY_DIR.glob("*.txt")):
    policy_text = policy_path.read_text(
        encoding="utf-8"
    )

    chunks = create_chunks(policy_text)

    for chunk_number, chunk in enumerate(chunks):
        policy_chunks.append({
            "text": chunk,
            "source": policy_path.name,
            "chunk_number": chunk_number
        })


policy_chunks_df = pd.DataFrame(policy_chunks)

print("Policy files:", len(list(POLICY_DIR.glob("*.txt"))))
print("Policy chunks:", len(policy_chunks_df))
print("Evaluation questions:", len(policy_eval_df))
# %%creating a chromaDB policy collection

import chromadb


chroma_client = chromadb.Client()

try:
    chroma_client.delete_collection(
        name="tataplay_policies"
    )
except Exception:
    pass


policy_collection = chroma_client.create_collection(
    name="tataplay_policies",
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)

policy_collection.add(
    ids=[
        f"{row['source']}_{row['chunk_number']}"
        for _, row in policy_chunks_df.iterrows()
    ],
    documents=policy_chunks_df["text"].tolist(),
    metadatas=[
        {
            "source": row["source"],
            "chunk_number": int(row["chunk_number"])
        }
        for _, row in policy_chunks_df.iterrows()
    ]
)

print(
    "Documents in collection:",
    policy_collection.count()
)


test_question = policy_eval_df.iloc[0]["question"]

retrieved = policy_collection.query(
    query_texts=[test_question],
    n_results=3
)

print("Question:")
print(test_question)

print("\nRetrieved policy chunks:")

for document, metadata, distance in zip(
    retrieved["documents"][0],
    retrieved["metadatas"][0],
    retrieved["distances"][0]):
    
    print("\nSource:", metadata["source"])
    print("Distance:", distance)
    print(document[:300])
# %%
# Test policy retrieval

test_question = policy_eval_df.iloc[0]["question"]

retrieved = policy_collection.query(
    query_texts=[test_question],
    n_results=3
)

print("Question:")
print(test_question)

print("\nRetrieved chunks:")

for document, metadata, distance in zip(
    retrieved["documents"][0],
    retrieved["metadatas"][0],
    retrieved["distances"][0]
):
    similarity = 1 - distance

    print("\nSource:", metadata["source"])
    print("Similarity:", round(similarity, 3))
    print(document[:300])
# %%
# Evaluate retrieval similarity for all policy questions

retrieval_results = []

for _, row in policy_eval_df.iterrows():
    question = row["question"]

    retrieved = policy_collection.query(
        query_texts=[question],
        n_results=1
    )

    top_document = retrieved["documents"][0][0]
    top_metadata = retrieved["metadatas"][0][0]
    top_distance = retrieved["distances"][0][0]

    top_similarity = 1 - top_distance

    retrieval_results.append({
        "question": question,
        "expected_file": row["expected_file"],
        "top_source": top_metadata["source"],
        "top_similarity": top_similarity,
        "top_document": top_document
    })


retrieval_results_df = pd.DataFrame(
    retrieval_results
)

print(
    retrieval_results_df[
        [
            "expected_file",
            "top_source",
            "top_similarity"
        ]
    ].to_string(index=False)
)
# %%ground policy



POLICY_FALLBACK = (
    "I don't have enough information to answer that."
)


policy_system_prompt = """
POLICY ASSISTANT

Answer only from the provided policy context.
Do not invent facts.
If the context does not contain enough information,
say that you do not have enough information to answer.
"""


def answer_policy_question(question):
    retrieved = policy_collection.query(
        query_texts=[question],
        n_results=3
    )

    top_distance = retrieved["distances"][0][0]
    top_similarity = 1 - top_distance

    if top_similarity < 0.32:
        return {
            "answer": POLICY_FALLBACK,
            "similarity": top_similarity,
            "called_model": False
        }

    context_parts = []

    for document, metadata in zip(
        retrieved["documents"][0],
        retrieved["metadatas"][0]
    ):
        context_parts.append(
            f"[{metadata['source']}]\n{document}"
        )

    context = "\n\n".join(context_parts)

    user_prompt = (
        "CONTEXT:\n"
        + context
        + "\n\nQUESTION:\n"
        + question
    )

    answer = call_llm([
        {
            "role": "system",
            "content": policy_system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ])

    return {
        "answer": answer,
        "similarity": top_similarity,
        "called_model": True
    }

# %%testing with answerable question
answerable_question = policy_eval_df[
    policy_eval_df["expected_file"].notna()
].iloc[0]["question"]

print(answer_policy_question(answerable_question))

# %%testing with unanswerable question
unanswerable_question = policy_eval_df[
    policy_eval_df["expected_file"].isna()
].iloc[0]["question"]

print(answer_policy_question(unanswerable_question))
# %%testing all questions

rag_results = []

for _, row in policy_eval_df.iterrows():
    question = row["question"]

    answer_result = answer_policy_question(
        question
    )

    top_chunks = policy_collection.query(
        query_texts=[question],
        n_results=3
    )

    retrieved_sources = [
        metadata["source"]
        for metadata in top_chunks["metadatas"][0]
    ]

    expected_file = row["expected_file"]

    if pd.isna(expected_file):
        file_correct = True
        fact_correct = (
            answer_result["answer"]
            == POLICY_FALLBACK
        )
    else:
        file_correct = expected_file in retrieved_sources
        fact_correct = (
            str(row["expected_fact"]).lower()
            in answer_result["answer"].lower()
        )

    rag_results.append({
        "question": question,
        "expected_file": expected_file,
        "answer": answer_result["answer"],
        "similarity": answer_result["similarity"],
        "called_model": answer_result["called_model"],
        "file_correct": file_correct,
        "fact_correct": fact_correct
    })


rag_eval_df = pd.DataFrame(rag_results)

print("\nRAG evaluation")
print(
    rag_eval_df[
        [
            "expected_file",
            "similarity",
            "called_model",
            "file_correct",
            "fact_correct"
        ]
    ].to_string(index=False)
)

print(
    "\nCorrect file retrieval:",
    rag_eval_df["file_correct"].sum()
)

print(
    "Correct facts or fallback:",
    rag_eval_df["fact_correct"].sum()
)

rag_eval_df.to_csv(
    r"D:\Masai\capstone project\outputs\rag_eval.csv",
    index=False
)

# %%
ungrounded_system_prompt = """
POLICY ASSISTANT

Answer the user's question.
"""


ungrounded_results = []

answerable_questions = policy_eval_df[
    policy_eval_df["expected_file"].notna()
]


for _, row in answerable_questions.iterrows():
    question = row["question"]

    ungrounded_answer = call_llm([
        {
            "role": "system",
            "content": ungrounded_system_prompt
        },
        {
            "role": "user",
            "content": question
        }
    ])

    expected_fact = str(
        row["expected_fact"]
    ).lower()

    grounded_answer = rag_eval_df[
        rag_eval_df["question"] == question
    ].iloc[0]["answer"]

    ungrounded_results.append({
        "question": question,
        "grounded_answer": grounded_answer,
        "ungrounded_answer": ungrounded_answer,
        "grounded_contains_fact": (
            expected_fact
            in grounded_answer.lower()
        ),
        "ungrounded_contains_fact": (
            expected_fact
            in ungrounded_answer.lower()
        )
    })


ungrounded_results_df = pd.DataFrame(
    ungrounded_results
)

print(
    ungrounded_results_df[
        [
            "grounded_contains_fact",
            "ungrounded_contains_fact"
        ]
    ].value_counts()
)

print(
    "\nGrounded correct:",
    ungrounded_results_df[
        "grounded_contains_fact"
    ].sum()
)

print(
    "Ungrounded correct:",
    ungrounded_results_df[
        "ungrounded_contains_fact"
    ].sum()
)
# %%
# Part D — Task 5: retention brief inputs

priority_df = pd.read_csv(
    r"D:\Masai\capstone project\outputs\retention_priority.csv"
)

saved_model = joblib.load(
    r"D:\Masai\capstone project\outputs\churn_model.joblib"
)

churn_model = saved_model["model"]
churn_threshold = saved_model["threshold"]


connection = sqlite3.connect(
    r"D:\Masai\capstone project\data\tataplay.db"
)


failed_recharge_query = """
SELECT
    s.subscriber_id,
    COUNT(
        CASE
            WHEN r.status = 'failed'
            AND r.recharge_date BETWEEN '2025-10-01'
            AND '2026-03-31'
            THEN 1
        END
    ) AS failed_recharges_6m
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
GROUP BY s.subscriber_id
"""


failed_recharge_facts = pd.read_sql_query(
    failed_recharge_query,
    connection
)

connection.close()


priority_df = priority_df.merge(
    failed_recharge_facts,
    on="subscriber_id",
    how="left"
)


priority_df["failed_recharges_6m"] = (
    priority_df["failed_recharges_6m"].fillna(0).astype(int)
)


def assign_risk_band(churn_probability):
    if churn_probability >= 0.40:
        return "High"

    if churn_probability >= 0.20:
        return "Medium"

    return "Low"


priority_df["risk_band"] = (
    priority_df["churn_probability"]
    .apply(assign_risk_band)
)


print(
    priority_df[
        [
            "subscriber_id",
            "churn_probability",
            "tenure_months",
            "failed_recharges_6m",
            "risk_band"
        ]
    ].to_string(index=False)
)

print("\nPriority subscribers:", len(priority_df))
# %%
priority_df = pd.read_csv(
    r"D:\Masai\capstone project\outputs\retention_priority.csv"
)

saved_model = joblib.load(
    r"D:\Masai\capstone project\outputs\churn_model.joblib"
)

churn_model = saved_model["model"]
churn_threshold = saved_model["threshold"]


connection = sqlite3.connect(
    r"D:\Masai\capstone project\data\tataplay.db"
)


failed_recharge_query = """
SELECT
    s.subscriber_id,
    COUNT(
        CASE
            WHEN r.status = 'failed'
            AND r.recharge_date BETWEEN '2025-10-01'
            AND '2026-03-31'
            THEN 1
        END
    ) AS failed_recharges_6m
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
GROUP BY s.subscriber_id
"""


failed_recharge_facts = pd.read_sql_query(
    failed_recharge_query,
    connection
)

connection.close()


priority_df = priority_df.merge(
    failed_recharge_facts,
    on="subscriber_id",
    how="left"
)


priority_df["failed_recharges_6m"] = (
    priority_df["failed_recharges_6m"].fillna(0).astype(int)
)


def assign_risk_band(churn_probability):
    if churn_probability >= 0.40:
        return "High"

    if churn_probability >= 0.20:
        return "Medium"

    return "Low"


priority_df["risk_band"] = (
    priority_df["churn_probability"]
    .apply(assign_risk_band)
)


print(
    priority_df[
        [
            "subscriber_id",
            "churn_probability",
            "tenure_months",
            "failed_recharges_6m",
            "risk_band"
        ]
    ].to_string(index=False)
)

print("\nPriority subscribers:", len(priority_df))
# %%
