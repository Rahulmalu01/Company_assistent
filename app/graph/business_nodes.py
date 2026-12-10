import json

from app.graph.general_nodes import generate_answer
from app.graph.state import AssistantState
from app.tools import search_business_data


# BUSINESS DATA RETRIEVAL
def business_lookup(state: AssistantState):
    records = search_business_data.invoke(
        {"question": state.get("routing_question", state["question"])}
    )
    parsed_records = json.loads(records)
    if not isinstance(parsed_records, dict):
        raise TypeError("Business data tool returned an invalid result.")
    if not any(parsed_records.get(group) for group in ("customers", "orders")):
        records = ""
    return {
        "business_context": records,
        "sources": []
    }

# BUSINESS DATA ANSWERING
def answer_business(state: AssistantState):
    return generate_answer(state)
