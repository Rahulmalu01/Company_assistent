import json
from io import BytesIO
from urllib.error import HTTPError
from urllib.parse import parse_qs

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.graph.business_nodes import business_lookup
from app.graph.classify import classify_question
from app.graph.document_nodes import document_lookup
from app.graph.general_nodes import (
    generate_answer,
    prepare_question_for_routing,
    translate_response,
)
from app.graph.workflow import build_graph
from app.services import translation, translation_cache, weather
from app.services.http_client import urlopen_with_retry
from app.services.language import detect_language
from app.services.translation import translate_text
from app.web import app


def test_document_question_is_translated_before_retrieval(monkeypatch):
    monkeypatch.setenv("DOCUMENT_LANGUAGE", "EN")
    calls = {}

    def translate(text, target_language):
        calls["translation"] = (text, target_language)
        return "What is the leave policy?"

    def retrieve(question):
        calls["retrieval"] = question
        return "Leave is 20 days.", [{"filename": "policy.pdf", "page": 1}]

    monkeypatch.setattr("app.graph.document_nodes.translate_text", translate)
    monkeypatch.setattr("app.graph.document_nodes.retrieve_context", retrieve)
    result = document_lookup({"question": "Quelle est la politique de congé?"})

    assert calls["translation"] == (
        "Quelle est la politique de congé?",
        "EN",
    )
    assert calls["retrieval"] == "What is the leave policy?"
    assert result["question"] == calls["retrieval"]
    assert result["original_question"] == "Quelle est la politique de congé?"
    assert result["detected_language"] == "FR"
    assert result["search_question"] == "What is the leave policy?"


def test_azure_receives_search_and_original_queries_and_answers_original_language(
    monkeypatch,
):
    received_messages = []

    def capture_messages(messages):
        received_messages.extend(messages.to_messages())
        return AIMessage(content="La réponse est dans le document.")

    monkeypatch.setattr(
        "app.services.azure.get_chat_model",
        lambda: RunnableLambda(capture_messages),
    )
    result = generate_answer({
        "question": "What is the leave policy?",
        "search_question": "What is the leave policy?",
        "original_question": "Quelle est la politique de congé?",
        "detected_language": "FR",
        "route": "documents",
        "context": "Employees receive 20 days of leave.",
        "sources": [{"filename": "policy.pdf", "page": 1}],
    })

    prompt_text = "\n".join(message.content for message in received_messages)
    normalized_prompt = " ".join(prompt_text.split())
    assert "What is the leave policy?" in prompt_text
    assert "Quelle est la politique de congé?" in prompt_text
    assert "Answer in the language of the original user question" in normalized_prompt
    assert result["answer"] == "La réponse est dans le document."


@pytest.mark.parametrize(
    ("question", "expected_language"),
    [
        ("¿Dónde está mi pedido?", "ES"),
        ("¿Qué tiempo hace en Madrid hoy?", "ES"),
        ("Où est mon colis?", "FR"),
        ("Quelle heure est-il ?", "FR"),
        ("नमस्ते, मेरा ऑर्डर कहाँ है?", "HI"),
        ("Qual é o status do pedido ORD-1002?", "PT-BR"),
        ("Wie ist das Wetter in Berlin heute?", "DE"),
        ("Where is my order?", "EN"),
    ],
)
def test_language_is_detected_from_question(question, expected_language):
    assert detect_language(question) == expected_language


@pytest.mark.parametrize(
    ("question", "language", "normalized", "expected_route"),
    [
        (
            "¿Qué tiempo hace en Madrid hoy?",
            "ES",
            "What is the weather in Madrid today?",
            "tool_weather",
        ),
        (
            "Quelle heure est-il ?",
            "FR",
            "What time is it now?",
            "tool_datetime",
        ),
        (
            "आज दिल्ली का मौसम कैसा है?",
            "HI",
            "What is the weather in Delhi today?",
            "tool_weather",
        ),
        (
            "¿Cuánto es 12 * 3?",
            "ES",
            "What is 12 * 3?",
            "tool_calculate",
        ),
        (
            "Qual é o status do pedido ORD-1002?",
            "PT-BR",
            "What is the status of order ORD-1002?",
            "business_data",
        ),
    ],
)
def test_non_english_questions_are_normalized_before_routing(
    monkeypatch,
    question,
    language,
    normalized,
    expected_route,
):
    calls = []

    def translate(text, target_language):
        calls.append((text, target_language))
        return normalized

    monkeypatch.setattr("app.graph.general_nodes.translate_text", translate)

    result = prepare_question_for_routing({
        "question": question,
        "detected_language": language,
    })

    assert calls == [(question, "EN-US")]
    assert result["routing_question"] == normalized
    assert classify_question(result["routing_question"])["route"] == expected_route


def test_non_english_weather_tool_answers_in_the_question_language(monkeypatch):
    calls = []

    def translate(text, target_language):
        calls.append((text, target_language))
        if target_language == "EN-US":
            return "What is the weather in Madrid today?"
        return "El pronóstico para Madrid está despejado."

    monkeypatch.setattr("app.graph.general_nodes.translate_text", translate)
    monkeypatch.setattr(
        "app.tools.get_weather_impl",
        lambda location: f"Forecast for {location}: clear sky.",
    )

    result = build_graph().invoke({
        "question": "¿Qué tiempo hace en Madrid hoy?",
    })

    assert result["route"] == "tool_weather"
    assert result["answer"] == "El pronóstico para Madrid está despejado."
    assert calls == [
        ("¿Qué tiempo hace en Madrid hoy?", "EN-US"),
        ("Forecast for Madrid: clear sky.", "ES"),
    ]


def test_business_lookup_uses_the_translated_routing_question():
    result = business_lookup({
        "question": "¿Cuál es el estado de mi pedido?",
        "routing_question": "What is the status of order ORD-1002?",
    })

    records = json.loads(result["business_context"])
    assert records["order"]["order_id"] == "ORD-1002"
    assert records["customer"]["name"] == "Mira Shah"


def test_business_lookup_dispatches_filtered_list_tools():
    all_customers = business_lookup({
        "question": "Show me the customers in the sample dataset.",
        "routing_question": "Show me the customers in the sample dataset.",
    })
    assert len(json.loads(all_customers["business_context"])["customers"]) == 100

    customers = business_lookup({
        "question": "Show me customers in Mumbai with segment SMB",
        "routing_question": "Show me customers in Mumbai with segment SMB",
    })
    customer_records = json.loads(customers["business_context"])["customers"]
    assert customer_records
    assert all(
        customer["city"] == "Mumbai" and customer["segment"] == "SMB"
        for customer in customer_records
    )

    orders = business_lookup({
        "question": "List orders with status shipped for customer CUS-003",
        "routing_question": "List orders with status shipped for customer CUS-003",
    })
    order_records = json.loads(orders["business_context"])["orders"]
    assert order_records
    assert all(
        order["status"] == "Shipped" and order["customer_id"] == "CUS-003"
        for order in order_records
    )


def test_business_lookup_dispatches_summary_and_date_range_tools():
    sales = business_lookup({
        "question": "How much revenue did we make?",
        "routing_question": "How much revenue did we make?",
    })
    sales_summary = json.loads(sales["business_context"])
    assert sales_summary["order_count"] == 200
    assert sales_summary["total_revenue_inr"] > 0

    products = business_lookup({
        "question": "What are sales by product?",
        "routing_question": "What are sales by product?",
    })
    product_summary = json.loads(products["business_context"])
    assert product_summary["products"]

    date_range = business_lookup({
        "question": "List orders from 2026-11-02 to 2026-11-05",
        "routing_question": "List orders from 2026-11-02 to 2026-11-05",
    })
    orders = json.loads(date_range["business_context"])["orders"]
    assert [order["order_id"] for order in orders] == ["ORD-1002", "ORD-1003"]


def test_tool_response_is_translated_to_detected_language(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "app.graph.general_nodes.translate_text",
        lambda text, language: calls.append((text, language)) or "उत्तर",
    )

    result = translate_response({
        "answer": "It is 21°C.",
        "answer_needs_translation": True,
        "detected_language": "HI",
    })

    assert calls == [("It is 21°C.", "HI")]
    assert result["answer"] == "उत्तर"


def test_transient_http_failure_is_retried(monkeypatch):
    attempts = []
    monkeypatch.setattr("app.services.http_client.time.sleep", lambda _: None)

    def open_url(request, timeout):
        attempts.append((request, timeout))
        if len(attempts) == 1:
            raise HTTPError(request, 503, "temporarily unavailable", {}, None)
        return BytesIO(b"ok")

    response = urlopen_with_retry(
        open_url,
        "https://service.test",
        timeout=4,
        service="test service",
        logger=translation.logger,
    )

    assert response.read() == b"ok"
    assert len(attempts) == 2
    assert attempts[0][1] == 4


def test_deepl_translation_posts_text_and_target(monkeypatch):
    monkeypatch.setenv("DEEPL_API_KEY", "test-key")
    request_data = {}

    def fake_urlopen(request, timeout):
        request_data["url"] = request.full_url
        request_data["authorization"] = request.get_header("Authorization")
        request_data["body"] = parse_qs(request.data.decode("utf-8"))
        request_data["timeout"] = timeout
        return BytesIO(json.dumps({
            "translations": [{"text": "Bonjour"}],
        }).encode("utf-8"))

    monkeypatch.setattr(translation, "urlopen", fake_urlopen)

    assert translate_text("Hello", "fr") == "Bonjour"
    assert request_data["url"] == "https://api-free.deepl.com/v2/translate"
    assert request_data["authorization"] == "DeepL-Auth-Key test-key"
    assert request_data["body"] == {"text": ["Hello"], "target_lang": ["FR"]}


def test_deepl_translation_requires_key(monkeypatch):
    monkeypatch.setenv("DEEPL_API_KEY", "")

    with pytest.raises(RuntimeError, match="DEEPL_API_KEY"):
        translate_text("Hello", "FR")


def test_translation_cache_only_translates_new_text_and_language(monkeypatch):
    class MemoryCollection:
        def __init__(self):
            self.documents = {}

        def find_one(self, query):
            return self.documents.get(query["_id"])

        def insert_one(self, document):
            self.documents[document["_id"]] = document

    collection = MemoryCollection()
    calls = []

    monkeypatch.setattr(
        translation_cache,
        "_get_collection",
        lambda: collection,
    )
    monkeypatch.setattr(
        translation_cache,
        "translate_text",
        lambda text, language: calls.append((text, language))
        or f"{language}: {text}",
    )

    assert translation_cache.get_cached_translation("Hello", "FR") == "FR: Hello"
    assert translation_cache.get_cached_translation("Hello", "FR") == "FR: Hello"
    assert translation_cache.get_cached_translation("Hello", "DE") == "DE: Hello"

    assert calls == [("Hello", "FR"), ("Hello", "DE")]
    assert len(collection.documents) == 2
    assert all(
        "Hello" not in document
        for document in collection.documents.values()
    )


def test_translation_cache_requires_mongodb_uri(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "")

    with pytest.raises(RuntimeError, match="MONGODB_URI"):
        translation_cache.get_cached_translation("Hello", "FR")


def test_selected_response_language_translates_final_answer(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "app.graph.general_nodes.translate_text",
        lambda text, language: calls.append((text, language)) or "Bonjour",
    )

    result = translate_response({
        "answer": "Hello",
        "response_language": "FR",
    })

    assert calls == [("Hello", "FR")]
    assert result["answer"] == "Bonjour"


def test_chat_api_forwards_requested_response_language(monkeypatch):
    received = {}

    class FakeGraph:
        def invoke(self, state):
            received.update(state)
            return {
                "answer": "Bonjour",
                "route": "documents",
                "sources": [],
            }

    monkeypatch.setattr("app.web.get_graph", lambda: FakeGraph())

    response = TestClient(app).post(
        "/api/v1/chat",
        json={"question": "Hello", "response_language": "FR"},
    )

    assert response.status_code == 200
    assert received["response_language"] == "FR"
    assert response.json()["answer"] == "Bonjour"


def test_chat_api_detects_question_language(monkeypatch, tmp_path):
    received = {}
    monkeypatch.setenv("CHAT_HISTORY_PATH", str(tmp_path / "chats.sqlite3"))

    class FakeGraph:
        def invoke(self, state):
            received.update(state)
            return {"answer": "उत्तर", "route": "tool_calculate", "sources": []}

    monkeypatch.setattr("app.web.get_graph", lambda: FakeGraph())
    response = TestClient(app).post(
        "/api/v1/chat",
        json={"question": "मेरा ऑर्डर कहाँ है?"},
    )

    assert response.status_code == 200
    assert received["detected_language"] == "HI"
    assert received["original_question"] == "मेरा ऑर्डर कहाँ है?"


def test_admin_panel_is_served():
    response = TestClient(app).get("/admin")

    assert response.status_code == 200
    assert "Chat history" in response.text
    assert response.text.count('id="displayLanguage"') == 1
    assert '<option value="EN" selected>English (default)</option>' in response.text
    assert response.text.index('id="displayLanguage"') < response.text.index(
        'id="loginView"'
    )


def test_chat_page_shows_weather_and_calculator_tool_examples():
    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert 'data-prompt="What is the current weather in Mumbai?"' in response.text
    assert 'data-prompt="What is 12 multiplied by 3?"' in response.text


def test_weather_request_routes_and_returns_open_meteo_result(monkeypatch):
    monkeypatch.setattr(
        "app.tools.get_weather_impl",
        lambda location: f"Forecast for {location}: clear sky.",
    )

    result = build_graph().invoke({
        "question": "What's the weather in Paris today?",
    })

    assert classify_question("What's the weather in Paris today?") == {
        "route": "tool_weather",
        "weather_location": "Paris",
    }
    assert result["route"] == "tool_weather"
    assert result["answer"] == "Forecast for Paris: clear sky."


def test_open_meteo_weather_formats_current_and_daily_forecast(monkeypatch):
    responses = iter([
        {
            "results": [{
                "name": "Paris",
                "admin1": "Ile-de-France",
                "country": "France",
                "latitude": 48.85,
                "longitude": 2.35,
            }],
        },
        {
            "current": {
                "temperature_2m": 19,
                "apparent_temperature": 18,
                "relative_humidity_2m": 61,
                "wind_speed_10m": 8,
                "weather_code": 1,
            },
            "daily": {
                "temperature_2m_max": [21],
                "temperature_2m_min": [13],
                "precipitation_probability_max": [10],
            },
        },
    ])
    requests = []

    def fake_get_json(url, params):
        requests.append((url, params))
        return next(responses)

    monkeypatch.setattr(weather, "_get_json", fake_get_json)

    result = weather.get_weather_impl("Paris")

    assert requests[0][0] == weather.GEOCODING_URL
    assert requests[0][1]["name"] == "Paris"
    assert requests[1][0] == weather.FORECAST_URL
    assert requests[1][1]["forecast_days"] == "1"
    assert "Weather for Paris, Ile-de-France, France: mainly clear" in result
    assert "19°C currently (feels like 18°C)" in result
    assert "Today's high/low: 21°C/13°C" in result
    assert "Source: Open-Meteo." in result
