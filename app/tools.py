import json
import re
from datetime import date, datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

from app.data import load_sample_data
from app.services.weather import get_weather_impl

# --------------------------------------------------
# BUSINESS DATA SEARCH
# --------------------------------------------------

def search_business_data_impl(question: str) -> str:
    """
    Normal Python function for deterministic business lookup.
    """
    data = load_sample_data()
    normalized = question.casefold()
    asks_customers = bool(re.search(r"\b(customer|client|account)s?\b", normalized))
    asks_orders = bool(re.search(
        r"\b(order|sale|revenue|product|delivery|shipment|pending|status|amount|invoice)s?\b",
        normalized,
    ))

    customer_id = re.search(r"\bCUS-\d+\b", question, re.IGNORECASE)
    order_id = re.search(r"\bORD-\d+\b", question, re.IGNORECASE)
    if customer_id:
        asks_customers = True
    if order_id:
        asks_orders = True

    if not asks_customers and not asks_orders:
        asks_customers = asks_orders = True

    ignored_words = {
        "a", "all", "and", "are", "can", "customer", "customers", "data",
        "dataset", "did", "do", "does", "find", "for", "from", "how", "in",
        "is", "many", "make", "me", "much", "of", "order", "orders", "our",
        "please", "record", "records", "sample", "show", "the", "total",
        "what", "which", "who", "with", "sales", "revenue", "product",
        "delivery", "shipment", "status", "amount", "invoice",
    }
    tokens = [
        token.casefold()
        for token in re.findall(r"[\w.-]+", question)
        if len(token) > 2 and token.casefold() not in ignored_words
    ]

    found = {"customers": [], "orders": []}
    if asks_customers:
        for row in data["customers"]:
            haystack = " ".join(str(value) for value in row.values()).casefold()
            id_matches = (
                customer_id
                and row["customer_id"].casefold()
                == customer_id.group().casefold()
            )
            if id_matches or (
                not customer_id
                and (not tokens or any(token in haystack for token in tokens))
            ):
                found["customers"].append(row)

    if asks_orders:
        for row in data["orders"]:
            haystack = " ".join(str(value) for value in row.values()).casefold()
            id_matches = (
                order_id
                and row["order_id"].casefold() == order_id.group().casefold()
            )
            if id_matches or (
                not order_id
                and (not tokens or any(token in haystack for token in tokens))
            ):
                found["orders"].append(row)

    if order_id and found["orders"]:
        related_customer_ids = {
            row["customer_id"] for row in found["orders"]
        }
        found["customers"] = [
            row for row in data["customers"]
            if row["customer_id"] in related_customer_ids
        ]

    return json.dumps(found, ensure_ascii=False)


def _json_result(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)


def lookup_customer_impl(customer_id: str) -> str:
    customers = load_sample_data()["customers"]
    customer = next(
        (
            row for row in customers
            if row["customer_id"].casefold() == customer_id.casefold()
        ),
        None,
    )
    return _json_result({"customer": customer})


def lookup_order_impl(order_id: str) -> str:
    data = load_sample_data()
    order = next(
        (
            row for row in data["orders"]
            if row["order_id"].casefold() == order_id.casefold()
        ),
        None,
    )
    customer = None
    if order:
        customer = next(
            (
                row for row in data["customers"]
                if row["customer_id"] == order["customer_id"]
            ),
            None,
        )
    return _json_result({"order": order, "customer": customer})


def list_customers_impl(city: str = "", segment: str = "") -> str:
    customers = load_sample_data()["customers"]
    if city:
        customers = [
            row for row in customers
            if row["city"].casefold() == city.casefold()
        ]
    if segment:
        customers = [
            row for row in customers
            if row["segment"].casefold() == segment.casefold()
        ]
    return _json_result({"customers": customers})


def list_orders_impl(status: str = "", customer_id: str = "") -> str:
    orders = load_sample_data()["orders"]
    if status:
        orders = [
            row for row in orders
            if row["status"].casefold() == status.casefold()
        ]
    if customer_id:
        orders = [
            row for row in orders
            if row["customer_id"].casefold() == customer_id.casefold()
        ]
    return _json_result({"orders": orders})


def summarize_sales_impl() -> str:
    orders = load_sample_data()["orders"]
    revenue = sum(order["amount_inr"] for order in orders)
    status_counts = {}
    for order in orders:
        status_counts[order["status"]] = (
            status_counts.get(order["status"], 0) + 1
        )
    return _json_result({
        "order_count": len(orders),
        "total_revenue_inr": revenue,
        "average_order_value_inr": revenue / len(orders) if orders else 0,
        "orders_by_status": status_counts,
    })


def summarize_products_impl() -> str:
    products = {}
    for order in load_sample_data()["orders"]:
        summary = products.setdefault(
            order["product"],
            {"order_count": 0, "revenue_inr": 0},
        )
        summary["order_count"] += 1
        summary["revenue_inr"] += order["amount_inr"]
    return _json_result({"products": products})


def get_orders_by_date_range_impl(start_date: str, end_date: str) -> str:
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if start > end:
        raise ValueError("start_date must be on or before end_date.")

    orders = [
        order for order in load_sample_data()["orders"]
        if start <= date.fromisoformat(order["order_date"]) <= end
    ]
    return _json_result({"orders": orders})


# --------------------------------------------------
# LANGCHAIN BUSINESS TOOL
# --------------------------------------------------

@tool
def search_business_data(question: str) -> str:
    """
    Search fictional customer and order records.
    Use for customer, order, sales, revenue,
    delivery, and order-status questions.
    """
    return search_business_data_impl(question)


@tool
def lookup_customer(customer_id: str) -> str:
    """Look up one customer by customer ID, such as CUS-001."""
    return lookup_customer_impl(customer_id)


@tool
def lookup_order(order_id: str) -> str:
    """Look up one order by order ID and include its customer."""
    return lookup_order_impl(order_id)


@tool
def list_customers(city: str = "", segment: str = "") -> str:
    """List customers, optionally filtering by city or customer segment."""
    return list_customers_impl(city, segment)


@tool
def list_orders(status: str = "", customer_id: str = "") -> str:
    """List orders, optionally filtering by status or customer ID."""
    return list_orders_impl(status, customer_id)


@tool
def summarize_sales() -> str:
    """Summarize order count, total and average revenue, and order statuses."""
    return summarize_sales_impl()


@tool
def summarize_products() -> str:
    """Summarize order count and revenue grouped by product."""
    return summarize_products_impl()


@tool
def get_orders_by_date_range(start_date: str, end_date: str) -> str:
    """List orders between inclusive ISO dates (YYYY-MM-DD)."""
    return get_orders_by_date_range_impl(start_date, end_date)


# --------------------------------------------------
# CALCULATOR
# --------------------------------------------------

@tool
def calculate(expression: str) -> str:
    """
    Perform a mathematical calculation.
    """
    import ast
    import operator
    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }
    def evaluate(node):
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError("Only numbers are allowed.")
            return node.value
        if isinstance(node, ast.BinOp):
            operation = operations.get(type(node.op))
            if operation is None:
                raise ValueError("Unsupported operation.")
            return operation(
                evaluate(node.left),
                evaluate(node.right)
            )
        if isinstance(node, ast.UnaryOp):
            operation = operations.get(type(node.op))
            if operation is None:
                raise ValueError("Unsupported operation.")
            return operation(evaluate(node.operand))
        raise ValueError("Invalid expression.")
    try:
        tree = ast.parse(expression, mode="eval")
        return str(evaluate(tree.body))
    except Exception:
        return "Invalid mathematical expression."

# --------------------------------------------------
# DATE AND TIME
# --------------------------------------------------
@tool
def get_current_datetime() -> str:
    """
    Get the current date and time in Indian Standard Time.
    """
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    return now.strftime("%d-%m-%Y %I:%M:%S %p IST")


@tool
def get_weather(location: str) -> str:
    """Get current conditions and today's forecast for a city or location."""
    return get_weather_impl(location)


# --------------------------------------------------
# TOOL REGISTRY
# --------------------------------------------------
TOOLS = [
    search_business_data,
    lookup_customer,
    lookup_order,
    list_customers,
    list_orders,
    summarize_sales,
    summarize_products,
    get_orders_by_date_range,
    calculate,
    get_current_datetime,
    get_weather,
]
