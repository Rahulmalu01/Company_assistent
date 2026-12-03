from langchain_core.prompts import ChatPromptTemplate

from app.graph.classify import FALLBACK_RESPONSE
from app.graph.state import AssistantState
from app.tools import calculate, get_current_datetime
from app.utils.text import extract_text

BUSINESS_FALLBACK_RESPONSE = (
    "I couldn't find matching customer or order records. "
    "Please check the identifier or try a more specific query."
)


def answer_with_tool(state: AssistantState):
    if state.get("route") == "tool_datetime":
        answer = get_current_datetime.invoke({})
    else:
        answer = calculate.invoke({
            "expression": state.get("tool_expression", "")
        })
    return {"answer": str(answer)}

def generate_answer(state: AssistantState):
    context = state.get("context", "")
    business_context = state.get("business_context", "")
    if business_context.strip():
        context = "BUSINESS RECORDS:\n" + business_context

    is_business = state.get("route") == "business_data"
    fallback = BUSINESS_FALLBACK_RESPONSE if is_business else FALLBACK_RESPONSE
    grounding = (
        "Use only the supplied business records."
        if is_business
        else "Use only the supplied document context."
    )

    if not context.strip():
        return {"answer": fallback}

    from app.services.azure import get_chat_model

    model = get_chat_model()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are a strictly grounded company assistant.
{grounding}
Do not use pretrained knowledge, assumptions, guesses, or external
information. Do not invent facts. If the supplied context does not
support an answer, return the fallback response exactly. For document
answers, mention filenames and page numbers when supplied.
Fallback response: {fallback}
            """
        ),
        (
            "human",
            """
USER QUESTION:
{question}
SUPPLIED CONTEXT:
{context}
AVAILABLE REFERENCES:
{sources}
Answer using only the supplied context above.
            """
        )
    ])
    result = (prompt | model).invoke({
        "question": state["question"],
        "context": context,
        "sources": state.get("sources", []),
        "fallback": fallback,
        "grounding": grounding,
    })
    answer = extract_text(result.content)
    if not answer:
        answer = fallback
    return {"answer": answer}
