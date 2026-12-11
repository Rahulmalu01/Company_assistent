
import re

FALLBACK_RESPONSE = (
    "I couldn't find a relevant reference for your question "
    "in the uploaded company documents. Please upload the "
    "relevant document or contact the appropriate department "
    "for clarification."
)

BUSINESS_TERMS = re.compile(
    r"\b(customers?|clients?|accounts?|orders?|sales|revenue|products?|"
    r"deliver(?:y|ies)|shipments?|pending|statuses?|amounts?|invoices?|"
    r"purchases?|segments?|customer id|order id)\b|"
    r"\b(?:CUS|ORD)-\d+\b",
    re.IGNORECASE,
)
DOCUMENT_TERMS = re.compile(
    r"\b(policy|procedure|manual|handbook|document|uploaded|file|"
    r"contract|guideline)\b",
    re.IGNORECASE,
)
DATETIME_TERMS = re.compile(
    r"\b(now|current date|current time|date today|time now|"
    r"what date is it|what time is it|what day is it|today's date|"
    r"what is the date|what is the time)\b",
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
    r"\b(weather|whether|forecast|temperature|rain|snow|climate|sunny|cloudy|"
    r"wind|windy|humidity|humid|hot|cold)\b",
    re.IGNORECASE,
)
WORD_CALCULATION_PATTERN = re.compile(
    r"(?<![\w.])-?\d+(?:\.\d+)?\s*"
    r"(?:plus|minus|times|multiplied by|divided by|over|modulo|"
    r"to the power of)\s*-?\d+(?:\.\d+)?"
    r"(?:\s*(?:plus|minus|times|multiplied by|divided by|over|modulo|"
    r"to the power of)\s*-?\d+(?:\.\d+)?)*(?![\w.])",
    re.IGNORECASE,
)
GREETING_OR_HELP = re.compile(
    r"^\s*(?:hi|hello|hey|good morning|good afternoon|good evening|"
    r"what can you do|what are your capabilities|how can you help)"
    r"[\s.!?]*$",
    re.IGNORECASE,
)
WORD_OPERATORS = {
    "multiplied by": "*",
    "divided by": "/",
    "to the power of": "**",
    "plus": "+",
    "minus": "-",
    "times": "*",
    "over": "/",
    "modulo": "%",
}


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
    if DOCUMENT_TERMS.search(question):
        return {"route": "documents"}

    if WEATHER_TERMS.search(question):
        return {
            "route": "tool_weather",
            "weather_location": _weather_location(question),
        }

    if BUSINESS_TERMS.search(question):
        return {"route": "business_data"}

    if DATETIME_TERMS.search(question):
        return {"route": "tool_datetime"}

    calculation = CALCULATION_PATTERN.search(question)
    if not calculation:
        calculation = WORD_CALCULATION_PATTERN.search(question)
    if calculation and not DATE_LITERAL_PATTERN.fullmatch(calculation.group()):
        expression = calculation.group().replace("^", "**")
        for word, operator in WORD_OPERATORS.items():
            expression = re.sub(
                rf"\b{re.escape(word)}\b",
                operator,
                expression,
                flags=re.IGNORECASE,
            )
        return {
            "route": "tool_calculate",
            "tool_expression": expression,
        }

    if GREETING_OR_HELP.fullmatch(question):
        return {"route": "general"}

    return {"route": "documents"}
