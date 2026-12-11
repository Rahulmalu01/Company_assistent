import json
import sqlite3
from datetime import UTC, datetime

from fastapi.testclient import TestClient

from app.services.chat_history import get_chats, save_chat
from app.web import app


def test_chat_endpoint_persists_history(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAT_HISTORY_PATH", str(tmp_path / "chats.sqlite3"))

    class FakeGraph:
        def invoke(self, state):
            return {
                "answer": "The order is on its way.",
                "route": "business_data",
                "sources": [{"filename": "orders.pdf", "page": 2}],
            }

    monkeypatch.setattr("app.web.get_graph", lambda: FakeGraph())
    response = TestClient(app).post(
        "/api/v1/chat",
        json={
            "question": "Where is my order?",
            "user_id": "employee-42",
            "anonymous_id": "browser-42",
        },
    )

    assert response.status_code == 200
    chats = get_chats()
    assert len(chats) == 1
    assert chats[0]["question"] == "Where is my order?"
    assert chats[0]["answer"] == "The order is on its way."
    assert chats[0]["user_id"] == "employee-42"
    assert chats[0]["anonymous_id"] == "browser-42"


def test_admin_history_filters_by_content_user_route_and_date(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("ADMIN_USERNAME", "site-admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "a-strong-password")
    monkeypatch.setenv("CHAT_HISTORY_PATH", str(tmp_path / "chats.sqlite3"))
    save_chat(
        "Where is order ORD-1002?",
        "It is on its way.",
        "business_data",
        [],
        user_id="employee-42",
        anonymous_id="browser-42",
    )
    save_chat(
        "What is the document policy?",
        "The policy is available.",
        "documents",
        [],
        anonymous_id="browser-99",
    )
    today = datetime.now(UTC).date().isoformat()

    response = TestClient(app).get(
        "/api/v1/admin/chats",
        params={
            "q": "ORD-1002",
            "user_id": "employee-42",
            "route": "business_data",
            "date_from": today,
            "date_to": today,
        },
        auth=("site-admin", "a-strong-password"),
    )

    assert response.status_code == 200
    chats = response.json()["chats"]
    assert len(chats) == 1
    assert chats[0]["user_id"] == "employee-42"
    assert chats[0]["anonymous_id"] == "browser-42"

    anonymous_response = TestClient(app).get(
        "/api/v1/admin/chats",
        params={"user_id": "browser-99"},
        auth=("site-admin", "a-strong-password"),
    )
    assert len(anonymous_response.json()["chats"]) == 1
    assert anonymous_response.json()["chats"][0]["anonymous_id"] == "browser-99"


def test_existing_chat_history_is_migrated_without_losing_records(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "chats.sqlite3"
    monkeypatch.setenv("CHAT_HISTORY_PATH", str(database_path))
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE chats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                route TEXT NOT NULL,
                sources TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO chats (created_at, question, answer, route, sources)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now(UTC).isoformat(),
                "Previous question",
                "Previous answer",
                "documents",
                json.dumps([]),
            ),
        )

    previous_chats = get_chats()
    assert len(previous_chats) == 1
    assert previous_chats[0]["question"] == "Previous question"
    assert previous_chats[0]["user_id"] is None
    assert previous_chats[0]["anonymous_id"] is None


def test_admin_history_requires_auth_and_translates_chat(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", "site-admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "a-strong-password")
    monkeypatch.setenv("CHAT_HISTORY_PATH", str(tmp_path / "chats.sqlite3"))
    save_chat(
        "Where is my order?",
        "Your order is on its way.",
        "business_data",
        [{"filename": "orders.pdf", "page": 2}],
    )
    translations = []

    def translate(text, language):
        translations.append((text, language))
        return f"{language}: {text}"

    monkeypatch.setattr("app.web.get_cached_translation", translate)
    client = TestClient(app)

    assert client.get("/api/v1/admin/chats").status_code == 401
    response = client.get(
        "/api/v1/admin/chats?language=FR",
        auth=("site-admin", "a-strong-password"),
    )

    assert response.status_code == 200
    data = response.json()
    assert data["language"] == "FR"
    assert len(data["chats"]) == 1
    chat = data["chats"][0]
    assert chat["id"] == 1
    assert chat["created_at"]
    assert chat["question"] == "FR: Where is my order?"
    assert chat["answer"] == "FR: Your order is on its way."
    assert chat["route"] == "business_data"
    assert chat["sources"] == [{"filename": "orders.pdf", "page": 2}]
    assert translations == [
        ("Where is my order?", "FR"),
        ("Your order is on its way.", "FR"),
    ]


def test_admin_history_rejects_bad_credentials_and_language(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("ADMIN_USERNAME", "site-admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "a-strong-password")
    monkeypatch.setenv("CHAT_HISTORY_PATH", str(tmp_path / "chats.sqlite3"))
    client = TestClient(app)

    assert client.get(
        "/api/v1/admin/chats",
        auth=("site-admin", "wrong-password"),
    ).status_code == 401
    assert client.get(
        "/api/v1/admin/chats?language=XX",
        auth=("site-admin", "a-strong-password"),
    ).status_code == 422
