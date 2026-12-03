from langgraph.graph import END, START, StateGraph

from app.graph.business_nodes import answer_business, business_lookup
from app.graph.classify import classify_question
from app.graph.document_nodes import document_lookup
from app.graph.general_nodes import answer_with_tool, generate_answer
from app.graph.state import AssistantState


def build_graph():
    builder = StateGraph(AssistantState)
    builder.add_node(
        "classify",
        lambda state: classify_question(state["question"]),
    )
    builder.add_node("business_lookup", business_lookup)
    builder.add_node("answer_business", answer_business)
    builder.add_node("document_lookup", document_lookup)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("answer_with_tool", answer_with_tool)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        lambda state: state["route"],
        {
            "business_data": "business_lookup",
            "documents": "document_lookup",
            "tool_datetime": "answer_with_tool",
            "tool_calculate": "answer_with_tool",
        },
    )
    builder.add_edge("business_lookup", "answer_business")
    builder.add_edge("answer_business", END)
    builder.add_edge("document_lookup", "generate_answer")
    builder.add_edge("generate_answer", END)
    builder.add_edge("answer_with_tool", END)
    return builder.compile()
