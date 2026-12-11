import json
import re

from app.graph.general_nodes import generate_answer
from app.graph.state import AssistantState
from app.tools import (
    get_orders_by_date_range,
    list_customers,
    list_orders,
    lookup_customer,
    lookup_order,
    search_business_data,
    summarize_products,
    summarize_sales,
)


def _business_tool(question: str):
    customer_id = re.search(r"\bCUS-\d+\b", question, re.IGNORECASE)
    order_id = re.search(r"\bORD-\d+\b", question, re.IGNORECASE)
    list_orders_requested = re.search(
        r"\b(list|show)\b.*\borders?\b",
        question,
        re.IGNORECASE,
    )
    if order_id:
        return lookup_order, {"order_id": order_id.group()}
    if customer_id and not list_orders_requested:
        return lookup_customer, {"customer_id": customer_id.group()}

    date_values = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", question)
    if len(date_values) >= 2 and re.search(
        r"\border|shipment|delivery\b",
        question,
        re.IGNORECASE,
    ):
        return get_orders_by_date_range, {
            "start_date": date_values[0],
            "end_date": date_values[1],
        }

    if re.search(r"\b(products?)\b", question, re.IGNORECASE) and re.search(
        r"\b(summary|summarize|revenue|sales|total|top)\b",
        question,
        re.IGNORECASE,
    ):
        return summarize_products, {}

    if re.search(r"\b(sales|revenue)\b", question, re.IGNORECASE) and re.search(
        r"\b(total|summary|summarize|average|overall|report|how much|what is|what are)\b",
        question,
        re.IGNORECASE,
    ):
        return summarize_sales, {}

    if re.search(r"\b(list|show)\b.*\bcustomers\b", question, re.IGNORECASE):
        city = re.search(
            r"\b(?:in|from)\s+(?!the\b|our\b|sample\b|dataset\b)"
            r"([a-z][a-z -]*?)(?=\s+(?:with|segment)\b|[?.!,]|$)",
            question,
            re.IGNORECASE,
        )
        segment = re.search(
            r"\bsegment\s+(?:is\s+)?([a-z][a-z -]*?)(?=[?.!,]|$)",
            question,
            re.IGNORECASE,
        )
        return list_customers, {
            "city": city.group(1).strip() if city else "",
            "segment": segment.group(1).strip() if segment else "",
        }

    if list_orders_requested:
        status = re.search(
            r"\b(pending|processing|shipped|delivered|cancelled|canceled)\b",
            question,
            re.IGNORECASE,
        )
        return list_orders, {
            "status": status.group(1) if status else "",
            "customer_id": customer_id.group() if customer_id else "",
        }

    return search_business_data, {"question": question}


def _has_records(value) -> bool:
    if value is None:
        return False
    if isinstance(value, dict):
        return any(_has_records(item) for item in value.values())
    if isinstance(value, list):
        return bool(value)
    return True


# BUSINESS DATA RETRIEVAL
def business_lookup(state: AssistantState):
    question = state.get("routing_question", state["question"])
    tool, arguments = _business_tool(question)
    records = tool.invoke(arguments)
    parsed_records = json.loads(records)
    if not isinstance(parsed_records, dict):
        raise TypeError("Business data tool returned an invalid result.")
    if not _has_records(parsed_records):
        records = ""
    return {
        "business_context": records,
        "sources": []
    }

# BUSINESS DATA ANSWERING
def answer_business(state: AssistantState):
    return generate_answer(state)
