import logging
import secrets
import time
from datetime import date
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette import status

from app.config import get_settings
from app.graph import build_graph
from app.services.chat_history import get_chats, save_chat
from app.services.ingestion import ALLOWED, ingest_file
from app.services.language import detect_language
from app.services.translation_cache import get_cached_translation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="Company AI Knowledge Assistant", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
admin_security = HTTPBasic()
SUPPORTED_LANGUAGES = {
    "AR", "DE", "EN", "EN-GB", "EN-US", "ES", "FR", "HI", "IT", "JA",
    "KO", "NL", "PT-BR", "RU", "TH", "ZH",
}


@app.middleware("http")
async def log_request_lifecycle(request, call_next):
    started_at = time.perf_counter()
    logger.info("Request started: %s %s", request.method, request.url.path)
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Request failed: %s %s", request.method, request.url.path)
        raise
    logger.info(
        "Request completed: %s %s status=%d duration_ms=%.1f",
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - started_at) * 1000,
    )
    return response

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=6000)
    response_language: str | None = Field(default=None, min_length=2, max_length=10)
    user_id: str | None = Field(default=None, max_length=100)
    anonymous_id: str | None = Field(default=None, max_length=100)

    @field_validator("response_language")
    @classmethod
    def validate_response_language(cls, value):
        if value is None:
            return value
        normalized = value.strip().upper()
        if normalized not in SUPPORTED_LANGUAGES:
            raise ValueError("Unsupported response language.")
        return normalized

class ChatResponse(BaseModel):
    answer: str
    route: str
    sources: list[dict] = Field(default_factory=list)

@lru_cache(maxsize=1)
def get_graph():
    return build_graph()

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")

@app.get("/admin", include_in_schema=False)
def admin():
    return FileResponse(STATIC / "admin.html")

@app.get("/health")
def health():
    return {"status": "ok", "service": "company-ai-knowledge-assistant"}

@app.post("/api/v1/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "upload").name
    logger.info("Document upload started: %s", filename)
    if Path(filename).suffix.lower() not in ALLOWED:
        raise HTTPException(415, "Supported formats: PDF, DOCX, TXT, MD.")
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "Maximum upload size is 20 MB.")
    try:
        result = ingest_file(filename, raw)
        logger.info("Document upload completed: %s", filename)
        return {"status": "indexed", **result}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.exception("Document ingestion failed for %s", filename)
        raise HTTPException(
            502,
            (
                "Document indexing failed. Check backend logs and local "
                "embedding model configuration."
            ),
        ) from exc

@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(422, "Question must not be blank.")
    detected_language = detect_language(question)
    logger.info("Chat processing started; detected_language=%s", detected_language)
    try:
        result = get_graph().invoke({
            "question": question,
            "original_question": question,
            "detected_language": detected_language,
            "response_language": payload.response_language,
        })
        try:
            save_chat(
                question=question,
                answer=result.get("answer", "No answer returned."),
                route=result.get("route", "unknown"),
                sources=result.get("sources", []),
                user_id=payload.user_id,
                anonymous_id=payload.anonymous_id,
                detected_language=detected_language,
            )
        except Exception as exc:
            logger.exception("Failed to persist chat history")
            raise HTTPException(
                503,
                "The answer was generated, but chat history could not be saved.",
            ) from exc
        logger.info("Chat processing completed; route=%s", result.get("route"))
        return ChatResponse(
            answer=result.get("answer", "No answer returned."),
            route=result.get("route", "unknown"),
            sources=result.get("sources", []),
        )
    except HTTPException:
        raise
    except RuntimeError as exc:
        logger.exception("External service failed during chat processing")
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("Chat processing failed")
        raise HTTPException(
            502,
            (
                "The AI service could not process this request. Check "
                "backend logs and Azure configuration."
            ),
        ) from exc


def require_admin(
    credentials: HTTPBasicCredentials = Depends(admin_security),
) -> str:
    settings = get_settings()
    if not settings.admin_username or not settings.admin_password:
        logger.error("Admin access attempted without configured credentials")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Admin credentials are not configured.",
        )
    username_ok = secrets.compare_digest(
        credentials.username.encode("utf-8"),
        settings.admin_username.encode("utf-8"),
    )
    password_ok = secrets.compare_digest(
        credentials.password.encode("utf-8"),
        settings.admin_password.encode("utf-8"),
    )
    if not (username_ok and password_ok):
        logger.warning("Admin authentication failed")
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid admin credentials.",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


@app.get("/api/v1/admin/chats")
def admin_chats(
    query: str | None = Query(default=None, alias="q", max_length=500),
    user_id: str | None = Query(default=None, max_length=100),
    route: str | None = Query(default=None, max_length=50),
    date_from: date | None = None,
    date_to: date | None = None,
    language: str = Query(default="EN", min_length=2, max_length=10),
    _admin_user: str = Depends(require_admin),
):
    language = language.strip().upper()
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(422, "Unsupported display language.")
    if date_from and date_to and date_from > date_to:
        raise HTTPException(422, "From date must be on or before to date.")

    logger.info("Admin chat-history query started; language=%s", language)
    try:
        chats = get_chats(
            query=query,
            user_id=user_id,
            route=route,
            date_from=date_from.isoformat() if date_from else None,
            date_to=date_to.isoformat() if date_to else None,
        )
        if language != "EN":
            for chat in chats:
                chat["question"] = get_cached_translation(
                    chat["question"],
                    language,
                )
                chat["answer"] = get_cached_translation(
                    chat["answer"],
                    language,
                )
    except RuntimeError as exc:
        logger.exception("Admin chat-history query failed")
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("Admin chat-history query failed")
        raise HTTPException(500, "Could not load chat history.") from exc

    logger.info("Admin chat-history query completed; count=%d", len(chats))
    return {"language": language, "chats": chats}
