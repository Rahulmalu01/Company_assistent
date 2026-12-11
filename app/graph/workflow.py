import logging

from langgraph.graph import END, START, StateGraph

from app.graph.business_nodes import answer_business, business_lookup
from app.graph.classify import classify_question
from app.graph.document_nodes import document_lookup
from app.graph.general_nodes import (
    answer_with_tool,
    generate_answer,
    prepare_question_for_routing,
    translate_response,
)
from app.graph.state import AssistantState

logger = logging.getLogger(__name__)


def build_graph():
    builder = StateGraph(AssistantState)

    def logged_node(name, function):
        def run(state):
            logger.info("Workflow step %s started", name)
            try:
                result = function(state)
            except Exception:
                logger.exception("Workflow step %s failed", name)
                raise
            logger.info("Workflow step %s completed", name)
            return result
        return run

    builder.add_node(
        "prepare_question",
        logged_node("prepare_question", prepare_question_for_routing),
    )
    builder.add_node(
        "classify",
        logged_node(
            "classify",
            lambda state: classify_question(state["routing_question"]),
        ),
    )
    builder.add_node("business_lookup", logged_node("business_lookup", business_lookup))
    builder.add_node("answer_business", logged_node("answer_business", answer_business))
    builder.add_node("document_lookup", logged_node("document_lookup", document_lookup))
    builder.add_node("generate_answer", logged_node("generate_answer", generate_answer))
    builder.add_node(
        "answer_with_tool",
        logged_node("answer_with_tool", answer_with_tool),
    )
    builder.add_node(
        "translate_response",
        logged_node("translate_response", translate_response),
    )
    builder.add_edge(START, "prepare_question")
    builder.add_edge("prepare_question", "classify")
    builder.add_conditional_edges(
        "classify",
        lambda state: state["route"],
        {
            "business_data": "business_lookup",
            "documents": "document_lookup",
            "tool_datetime": "answer_with_tool",
            "tool_calculate": "answer_with_tool",
            "tool_weather": "answer_with_tool",
            "general": "answer_with_tool",
        },
    )
    builder.add_edge("business_lookup", "answer_business")
    builder.add_edge("answer_business", "translate_response")
    builder.add_edge("document_lookup", "generate_answer")
    builder.add_edge("generate_answer", "translate_response")
    builder.add_edge("answer_with_tool", "translate_response")
    builder.add_edge("translate_response", END)
    return builder.compile()
