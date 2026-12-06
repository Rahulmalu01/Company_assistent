
import re

FALLBACK_RESPONSE = (
    "I couldn't find a relevant reference for your question "
    "in the uploaded company documents. Please upload the "
    "relevant document or contact the appropriate department "
    "for clarification."
)

BUSINESS_TERMS = re.compile(
    r"\b(customer|client|account|order|sales|revenue|product|"
    r"delivery|shipment|pending|status|amount|invoice)\b|"
    r"\b(?:CUS|ORD)-\d+\b",
    re.IGNORECASE,
)
DOCUMENT_TERMS = re.compile(
    r"\b(policy|procedure|manual|handbook|document|uploaded|file|"
    r"contract|guideline)\b",
    re.IGNORECASE,
)
DATETIME_TERMS = re.compile(
    r"\b(now|today|current date|current time|date today|time now)\b",
    re.IGNORECASE,
)
CALCULATION_PATTERN = re.compile(
    r"(?<![\w.])-?\d+(?:\.\d+)?"
    r"(?:\s*(?:\+|-|\*|/|%|\^)\s*-?\d+(?:\.\d+)?)+"
    r"(?![\w.])"
)
DATE_LITERAL_PATTERN = re.compile(
    r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}-\d{1,2}-\d{2,4})\b"
)
WEATHER_TERMS = re.compile(
    r"\b(weather|forecast|temperature|rain|snow)\b",
    re.IGNORECASE,
)


def _weather_location(question: str) -> str:
    matches = list(re.finditer(r"\b(?:in|for|at|around)\s+", question, re.IGNORECASE))
    if not matches:
        return ""
    location = question[matches[-1].end():].strip(" \t\r\n?!.,")
    location = re.split(
        r"\b(?:today|tonight|tomorrow|this week|this weekend)\b",
        location,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" \t\r\n?!.,")
    return location


def classify_question(question: str) -> dict[str, str]:
    """Route locally so the user's ungrounded question is never sent to Azure."""
    if WEATHER_TERMS.search(question):
        return {
            "route": "tool_weather",
            "weather_location": _weather_location(question),
        }

    if BUSINESS_TERMS.search(question) and not DOCUMENT_TERMS.search(question):
        return {"route": "business_data"}

    if DATETIME_TERMS.search(question):
        return {"route": "tool_datetime"}

    calculation = CALCULATION_PATTERN.search(question)
    if calculation and not DATE_LITERAL_PATTERN.fullmatch(calculation.group()):
        expression = calculation.group().replace("^", "**")
        return {
            "route": "tool_calculate",
            "tool_expression": expression,
        }

    return {"route": "documents"}
