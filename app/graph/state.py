from typing import TypedDict


class AssistantState(TypedDict, total=False):
    question: str
    original_question: str
    routing_question: str
    search_question: str
    route: str
    context: str
    business_context: str
    tool_expression: str
    weather_location: str
    response_language: str | None
    detected_language: str
    answer_needs_translation: bool
    sources: list[dict]
    answer: str
