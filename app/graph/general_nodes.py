from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.graph.classify import FALLBACK_RESPONSE
from app.graph.state import AssistantState
from app.services.translation import translate_text
from app.tools import calculate, get_current_datetime, get_weather
from app.utils.text import extract_text

BUSINESS_FALLBACK_RESPONSE = (
    "I couldn't find matching customer or order records. "
    "Please check the identifier or try a more specific query."
)


def answer_with_tool(state: AssistantState):
    if state.get("route") == "tool_datetime":
        answer = get_current_datetime.invoke({})
    elif state.get("route") == "tool_weather":
        location = state.get("weather_location", "")
        if not location:
            answer = "Please include a city or location for the weather forecast."
        else:
            answer = get_weather.invoke({"location": location})
    else:
        answer = calculate.invoke({
            "expression": state.get("tool_expression", "")
        })
    return {"answer": str(answer)}


def translate_response(state: AssistantState):
    language = (state.get("response_language") or "").strip()
    answer = state.get("answer", "")
    if language and answer:
        answer = translate_text(answer, language)
    return {"answer": answer}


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

    document_language = get_settings().document_language
    if not context.strip():
        if not is_business and document_language != "EN":
            fallback = translate_text(fallback, document_language)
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
answers, answer in {document_language} and mention filenames and page numbers
when supplied.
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
        "document_language": document_language,
    })
    answer = extract_text(result.content)
    if not answer:
        answer = fallback
    return {"answer": answer}
