from app.config import get_settings
from app.graph.state import AssistantState
from app.services.ingestion import retrieve_context
from app.services.translation import translate_text


def document_lookup(state: AssistantState):
    question = translate_text(
        state["question"],
        get_settings().document_language,
    )
    context, sources = retrieve_context(question)
    return {
        "question": question,
        "context": context,
        "sources": sources,
        "answer": ""
    }
