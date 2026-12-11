import logging

from langchain_core.prompts import ChatPromptTemplate

from app.graph.classify import FALLBACK_RESPONSE
from app.graph.state import AssistantState
from app.services.language import detect_language
from app.services.translation import translate_text
from app.tools import calculate, get_current_datetime, get_weather
from app.utils.text import extract_text

logger = logging.getLogger(__name__)

BUSINESS_FALLBACK_RESPONSE = (
    "I couldn't find matching customer or order records. "
    "Please check the identifier or try a more specific query."
)
GENERAL_RESPONSE = (
    "Hello! I can help with company documents, customer and order records, "
    "calculations, weather, and the current date and time. What would you "
    "like to check?"
)


def prepare_question_for_routing(state: AssistantState):
    question = state.get("original_question", state["question"])
    language = state.get("detected_language") or detect_language(question)
    routing_question = question
    if language != "EN":
        routing_question = translate_text(question, "EN-US")
    return {
        "original_question": question,
        "detected_language": language,
        "routing_question": routing_question,
        "search_question": routing_question,
    }


def answer_with_tool(state: AssistantState):
    logger.info("Starting tool answer for route %s", state.get("route", "unknown"))
    if state.get("route") == "general":
        answer = GENERAL_RESPONSE
    elif state.get("route") == "tool_datetime":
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
    return {"answer": str(answer), "answer_needs_translation": True}


def translate_response(state: AssistantState):
    language = (
        state.get("response_language")
        or state.get("detected_language")
        or "EN"
    ).strip().upper()
    answer = state.get("answer", "")
    if answer and (
        state.get("response_language")
        or (state.get("answer_needs_translation") and language != "EN")
    ):
        logger.info("Translating response to %s", language)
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

    if not context.strip():
        logger.info("No grounded context found; returning fallback")
        return {"answer": fallback, "answer_needs_translation": True}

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
support an answer, return the fallback response exactly. Treat the search
query as a retrieval aid only. Answer in the language of the original user
question, not the search query, unless they are the same language. For
document answers, mention filenames and page numbers when supplied.
Fallback response: {fallback}
            """
        ),
        (
            "human",
            """
SEARCH QUERY USED FOR RETRIEVAL:
{search_question}
ORIGINAL USER QUESTION:
{original_question}
SUPPLIED CONTEXT:
{context}
AVAILABLE REFERENCES:
{sources}
Answer using only the supplied context above.
            """
        )
    ])
    result = (prompt | model).invoke({
        "search_question": state.get(
            "search_question",
            state.get("question", ""),
        ),
        "original_question": state.get(
            "original_question",
            state["question"],
        ),
        "context": context,
        "sources": state.get("sources", []),
        "fallback": fallback,
        "grounding": grounding,
    })
    answer = extract_text(result.content)
    if not answer:
        answer = fallback
    logger.info("Grounded answer generated for route %s", state.get("route"))
    return {
        "answer": answer,
        "answer_needs_translation": answer == fallback,
    }
