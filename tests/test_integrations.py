import json
from io import BytesIO
from urllib.error import HTTPError
from urllib.parse import parse_qs

import pytest
from fastapi.testclient import TestClient

from app.graph.classify import classify_question
from app.graph.document_nodes import document_lookup
from app.graph.general_nodes import translate_response
from app.graph.workflow import build_graph
from app.services import translation, weather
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


@pytest.mark.parametrize(
    ("question", "expected_language"),
    [
        ("¿Dónde está mi pedido?", "ES"),
        ("Où est mon colis?", "FR"),
        ("नमस्ते, मेरा ऑर्डर कहाँ है?", "HI"),
        ("Where is my order?", "EN"),
    ],
)
def test_language_is_detected_from_question(question, expected_language):
    assert detect_language(question) == expected_language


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
