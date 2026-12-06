import json

import pytest

from app.data import load_sample_data
from app.tools import (
    TOOLS,
    get_orders_by_date_range,
    list_customers,
    list_orders,
    lookup_customer,
    lookup_order,
    search_business_data_impl,
    summarize_products,
    summarize_sales,
)


def test_order_lookup_returns_requested_order():
    result = search_business_data_impl("What is the status of order ORD-1002?")
    data = json.loads(result)
    assert isinstance(data, dict)
    assert any(
        order.get("order_id") == "ORD-1002"
        for order in data["orders"]
    )


def test_additional_tools_are_registered():
    assert {
        "lookup_customer",
        "lookup_order",
        "list_customers",
        "list_orders",
        "summarize_sales",
        "summarize_products",
        "get_orders_by_date_range",
        "get_weather",
    }.issubset({registered_tool.name for registered_tool in TOOLS})


def test_customer_lookup_is_case_insensitive_and_handles_unknown_ids():
    assert json.loads(lookup_customer.invoke({"customer_id": "cus-001"}))[
        "customer"
    ]["name"] == "Aarav Mehta"
    assert json.loads(lookup_customer.invoke({"customer_id": "CUS-999"})) == {
        "customer": None
    }


def test_order_lookup_includes_related_customer():
    result = json.loads(lookup_order.invoke({"order_id": "ORD-1002"}))
    assert result["order"]["status"] == "Processing"
    assert result["customer"]["name"] == "Mira Shah"


def test_customer_and_order_filters():
    customers = json.loads(list_customers.invoke({"city": "mumbai"}))
    assert customers["customers"]
    assert all(row["city"] == "Mumbai" for row in customers["customers"])
    assert any(row["customer_id"] == "CUS-002" for row in customers["customers"])

    orders = json.loads(list_orders.invoke({
        "status": "shipped",
        "customer_id": "CUS-003",
    }))
    assert orders["orders"]
    assert all(
        row["status"] == "Shipped" and row["customer_id"] == "CUS-003"
        for row in orders["orders"]
    )
    assert any(row["order_id"] == "ORD-1003" for row in orders["orders"])


def test_sales_summary_aggregates_sample_orders():
    orders = load_sample_data()["orders"]
    result = json.loads(summarize_sales.invoke({}))
    expected_revenue = sum(order["amount_inr"] for order in orders)
    assert result["order_count"] == 200
    assert result["total_revenue_inr"] == expected_revenue
    assert result["average_order_value_inr"] == expected_revenue / 200
    assert sum(result["orders_by_status"].values()) == 200


def test_product_summary_groups_revenue_by_product():
    orders = [
        order for order in load_sample_data()["orders"]
        if order["product"] == "Analytics Starter"
    ]
    result = json.loads(summarize_products.invoke({}))
    assert result["products"]["Analytics Starter"] == {
        "order_count": len(orders),
        "revenue_inr": sum(order["amount_inr"] for order in orders),
    }


def test_date_range_is_inclusive_and_rejects_reversed_dates():
    result = json.loads(get_orders_by_date_range.invoke({
        "start_date": "2026-11-02",
        "end_date": "2026-11-05",
    }))
    assert [row["order_id"] for row in result["orders"]] == [
        "ORD-1002",
        "ORD-1003",
    ]

    with pytest.raises(ValueError, match="start_date"):
        get_orders_by_date_range.invoke({
            "start_date": "2026-11-05",
            "end_date": "2026-11-02",
        })
