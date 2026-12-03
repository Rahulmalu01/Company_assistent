import pytest

from app.graph.classify import classify_question
from app.graph.general_nodes import generate_answer
from app.graph.workflow import build_graph
from app.tools import search_business_data


def test_classification_is_local_and_routes_to_grounding_source():
    assert classify_question("What is our leave policy?") == {
        "route": "documents"
    }
    assert classify_question("What is our revenue policy?") == {
        "route": "documents"
    }
    assert classify_question("What is the status of ORD-1002?") == {
        "route": "business_data"
    }
    assert classify_question("What time is it now?") == {
        "route": "tool_datetime"
    }
    assert classify_question("What is 12 * 3?") == {
        "route": "tool_calculate",
        "tool_expression": "12 * 3",
    }
    assert classify_question("What happened on 2026-11-30?") == {
        "route": "documents"
    }


def test_calculation_is_answered_by_tool_without_azure():
    result = build_graph().invoke({"question": "What is 12 * 3?"})

    assert result["route"] == "tool_calculate"
    assert result["answer"] == "36"


def test_unmatched_document_query_does_not_call_azure(monkeypatch):
    def fail_if_called():
        raise AssertionError("Azure must not be called without context.")

    monkeypatch.setattr("app.services.azure.get_chat_model", fail_if_called)
    result = generate_answer({
        "question": "What is our leave policy?",
        "route": "documents",
        "context": "",
    })

    assert result["answer"].startswith(
        "I couldn't find a relevant reference"
    )


def test_unmatched_business_query_does_not_call_azure(monkeypatch):
    def fail_if_called():
        raise AssertionError("Azure must not be called without context.")

    monkeypatch.setattr("app.services.azure.get_chat_model", fail_if_called)
    result = build_graph().invoke({
        "question": "What is the status of unknown order ORD-9999?"
    })

    assert result["route"] == "business_data"
    assert result["answer"].startswith(
        "I couldn't find matching customer or order records."
    )


def test_business_tool_does_not_return_unrelated_records():
    result = search_business_data.invoke({
        "question": "What is the status of unknown order ORD-9999?"
    })

    assert '"customers": []' in result
    assert '"orders": []' in result


def test_revenue_query_returns_order_records_for_grounded_answer():
    result = search_business_data.invoke({
        "question": "What is our total sales revenue?"
    })

    assert '"order_id": "ORD-1001"' in result
    assert '"order_id": "ORD-1004"' in result


def test_order_lookup_includes_the_related_customer():
    result = search_business_data.invoke({
        "question": "Who placed order ORD-1002?"
    })

    assert '"name": "Mira Shah"' in result


def test_local_settings_do_not_require_azure_for_vector_storage(monkeypatch):
    for key in (
        "AZURE_OPENAI_BASE_URL",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_DEPLOYMENT",
    ):
        monkeypatch.setenv(key, "")

    from app.config import get_settings

    settings = get_settings()
    assert settings.base_url == ""
    assert settings.api_key == ""
    assert settings.chat_deployment == ""


def test_azure_chat_rejects_example_credentials(monkeypatch):
    monkeypatch.setenv(
        "AZURE_OPENAI_BASE_URL",
        "https://azure-openai-shop.openai.azure.com/openai/v1/",
    )
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "your-existing-key")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4-mini")

    from app.services.azure import get_chat_model

    get_chat_model.cache_clear()
    with pytest.raises(RuntimeError, match="AZURE_OPENAI_API_KEY"):
        get_chat_model()
