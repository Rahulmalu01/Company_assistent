from typing import TypedDict


class AssistantState(TypedDict, total=False):
    question: str
    route: str
    context: str
    business_context: str
    tool_expression: str
    weather_location: str
    response_language: str | None
    sources: list[dict]
    answer: str
