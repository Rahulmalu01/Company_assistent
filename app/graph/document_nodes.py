from app.services.ingestion import retrieve_context
from app.graph.state import AssistantState

def document_lookup(state: AssistantState):
    question = state["question"]
    context, sources = retrieve_context(question)
    return {
        "context": context,
        "sources": sources,
        "answer": ""
    }
