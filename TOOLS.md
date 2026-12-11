# Available Tools

The LangChain tools below are registered in `app.tools.TOOLS`. Business-data
tools read the 100 fictional customer records and 200 fictional orders in
`data/sample_data.json`. Their results are returned as JSON strings unless
noted otherwise.

The chat workflow routes recognized weather, calculation, date/time, and
business-data requests to their tools before considering document retrieval.
Business lookups use the matching ID, list, summary, or date-range tool when
the request is specific enough, and otherwise use `search_business_data`.
Greetings and capability questions are answered without a vector search.
Questions that need uploaded company knowledge are sent to ChromaDB.

## Business data

### `search_business_data`

Searches customer and order records using a natural-language question. It
recognizes customer and order IDs (for example, `CUS-001` or `ORD-1002`) and
searches the corresponding record fields for other terms. An order lookup
also includes its related customer when found.

- **Input:** `question` — the search question.
- **Output:** `{"customers": [...], "orders": [...]}`.
- **Example:** `{"question": "What is the status of ORD-1002?"}`

### `lookup_customer`

Looks up one customer by ID, case-insensitively.

- **Input:** `customer_id` — for example, `CUS-001`.
- **Output:** `{"customer": {...}}`, or `{"customer": null}` if there is no
  matching customer.

### `lookup_order`

Looks up one order by ID, case-insensitively, and includes the associated
customer when the order exists.

- **Input:** `order_id` — for example, `ORD-1002`.
- **Output:** `{"order": {...}, "customer": {...}}`. Both values are `null`
  when the order does not exist.

### `list_customers`

Lists customers, optionally filtering by exact city and/or customer segment.
Filters are case-insensitive; when omitted, all customers are returned.

- **Inputs:** `city` and `segment` (both optional strings).
- **Output:** `{"customers": [...]}`.
- **Example:** `{"city": "Mumbai", "segment": "SMB"}`

### `list_orders`

Lists orders, optionally filtering by exact status and/or customer ID.
Filters are case-insensitive; when omitted, all orders are returned.

- **Inputs:** `status` and `customer_id` (both optional strings).
- **Output:** `{"orders": [...]}`.
- **Example:** `{"status": "Shipped", "customer_id": "CUS-003"}`

### `summarize_sales`

Calculates a summary across all sample orders.

- **Input:** None.
- **Output:** `order_count`, `total_revenue_inr`,
  `average_order_value_inr`, and `orders_by_status`.

### `summarize_products`

Groups sample orders by product and totals the number of orders and revenue
for each product.

- **Input:** None.
- **Output:** `{"products": {"<product name>": {"order_count": n, "revenue_inr": n}}}`.

### `get_orders_by_date_range`

Returns orders whose order dates fall within the specified inclusive range.

- **Inputs:** `start_date` and `end_date` as ISO dates (`YYYY-MM-DD`).
- **Output:** `{"orders": [...]}`.
- **Errors:** Invalid ISO dates raise a date parsing error. A start date after
  the end date raises `ValueError`.

## Calculation and date/time

### `calculate`

Evaluates a numeric arithmetic expression. Supported operations are addition,
subtraction, multiplication, division, exponentiation (`**`), modulo, and
unary plus/minus. Only numeric literals and these operators are accepted;
other expressions return `Invalid mathematical expression.`

- **Input:** `expression` — for example, `12 * 3`.
- **Output:** The calculated value as a string, such as `"36"`.

### `get_current_datetime`

Returns the current date and time in Indian Standard Time (IST).

- **Input:** None.
- **Output:** A string in `DD-MM-YYYY HH:MM:SS AM/PM IST` format.

### `get_weather`

Looks up a location with Open-Meteo's free geocoding service and returns
current conditions and the day's high/low and precipitation probability.

- **Input:** `location` — a city or location name.
- **Output:** A readable forecast summary with Open-Meteo listed as the source.
- **Errors:** Network or provider failures raise an error; an unknown location
  returns a not-found message.

### `Service governed by other party `

Using wether app for tool call working

Docker Scout