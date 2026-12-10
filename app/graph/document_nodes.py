import logging

from app.config import get_settings
from app.graph.state import AssistantState
from app.services.ingestion import retrieve_context
from app.services.language import detect_language
from app.services.translation import translate_text

logger = logging.getLogger(__name__)


def document_lookup(state: AssistantState):
    original_question = state.get("original_question", state["question"])
    detected_language = state.get(
        "detected_language",
        detect_language(original_question),
    )
    logger.info("Starting document lookup in detected language %s", detected_language)
    question = translate_text(
        original_question,
        get_settings().document_language,
    )
    context, sources = retrieve_context(question)
    logger.info("Document lookup completed with %d source(s)", len(sources))
    return {
        "original_question": original_question,
        "detected_language": detected_language,
        "question": question,
        "search_question": question,
        "context": context,
        "sources": sources,
        "answer": "",
    }
