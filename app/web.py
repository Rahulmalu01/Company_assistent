import logging
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.graph import build_graph
from app.services.ingestion import ALLOWED, ingest_file

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="Company AI Knowledge Assistant", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=6000)
    response_language: str | None = Field(default=None, min_length=2, max_length=10)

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

@app.get("/health")
def health():
    return {"status": "ok", "service": "company-ai-knowledge-assistant"}

@app.post("/api/v1/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "upload").name
    if Path(filename).suffix.lower() not in ALLOWED:
        raise HTTPException(415, "Supported formats: PDF, DOCX, TXT, MD.")
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "Maximum upload size is 20 MB.")
    try:
        return {"status": "indexed", **ingest_file(filename, raw)}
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
    try:
        result = get_graph().invoke({
            "question": question,
            "response_language": payload.response_language,
        })
        return ChatResponse(
            answer=result.get("answer", "No answer returned."),
            route=result.get("route", "unknown"),
            sources=result.get("sources", []),
        )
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
