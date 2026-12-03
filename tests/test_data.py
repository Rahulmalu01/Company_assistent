from app.data import load_sample_data


def test_sample_data_has_customers_and_orders():
    data = load_sample_data()
    assert len(data["customers"]) == 100
    assert len(data["orders"]) == 200
    assert all("customer_id" in row for row in data["customers"])
    assert all("order_id" in row for row in data["orders"])
    customer_ids = {row["customer_id"] for row in data["customers"]}
    assert len(customer_ids) == len(data["customers"])
    assert all(order["customer_id"] in customer_ids for order in data["orders"])
    assert len({order["order_id"] for order in data["orders"]}) == len(data["orders"])
