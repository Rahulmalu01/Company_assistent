from typing import TypedDict

class AssistantState(TypedDict, total=False):
    question: str
    route: str
    context: str
    business_context: str
    tool_expression: str
    sources: list[dict]
    answer: str
