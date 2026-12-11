import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    chat_deployment: str
    chroma_path: str
    chroma_collection_name: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    retrieval_k: int
    documents_path: str
    hf_token: str = ""
    deepl_api_key: str = ""
    deepl_api_url: str = "https://api-free.deepl.com"
    mongodb_uri: str = ""
    mongodb_database: str = "company_ai_assistant"
    document_language: str = "EN"
    chat_history_path: str = "./data/chat_history.sqlite3"
    admin_username: str = ""
    admin_password: str = ""

def get_settings() -> Settings:
    """Load application configuration.
    Azure OpenAI is used only for chat generation.
    Hugging Face generates embeddings locally.
    """

    values = {
        "AZURE_OPENAI_BASE_URL": os.getenv("AZURE_OPENAI_BASE_URL", "").strip(),
        "AZURE_OPENAI_API_KEY": os.getenv("AZURE_OPENAI_API_KEY", "").strip(),
        "AZURE_OPENAI_DEPLOYMENT": os.getenv("AZURE_OPENAI_DEPLOYMENT", "").strip(),
    }

    chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "150"))
    retrieval_k = int(os.getenv("RETRIEVAL_K", "5"))

    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE."
        )

    if retrieval_k <= 0:
        raise ValueError("RETRIEVAL_K must be greater than zero.")

    base_url = values["AZURE_OPENAI_BASE_URL"]
    if base_url:
        base_url = base_url.rstrip("/") + "/"

    return Settings(
        base_url=base_url,
        api_key=values["AZURE_OPENAI_API_KEY"],
        chat_deployment=values["AZURE_OPENAI_DEPLOYMENT"],
        chroma_path=os.getenv(
            "CHROMA_PERSIST_DIRECTORY",
            "./data/chroma"
        ).strip(),
        chroma_collection_name=os.getenv(
            "CHROMA_COLLECTION_NAME",
            "company_knowledge_local"
        ).strip(),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2"
        ).strip(),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_k=retrieval_k,

        # Optional: only needed for Hugging Face Hub authentication.
        hf_token=os.getenv("HF_TOKEN", "").strip(),
        documents_path=os.getenv(
            "DOCUMENTS_DIRECTORY",
            "./documents"
        ).strip(),
        deepl_api_key=os.getenv("DEEPL_API_KEY", "").strip(),
        deepl_api_url=os.getenv(
            "DEEPL_API_URL",
            "https://api-free.deepl.com",
        ).strip().rstrip("/") or "https://api-free.deepl.com",
        mongodb_uri=os.getenv("MONGODB_URI", "").strip(),
        mongodb_database=(
            os.getenv("MONGODB_DATABASE", "company_ai_assistant").strip()
            or "company_ai_assistant"
        ),
        document_language=(
            os.getenv("DOCUMENT_LANGUAGE", "EN").strip().upper() or "EN"
        ),
        chat_history_path=(
            os.getenv("CHAT_HISTORY_PATH", "./data/chat_history.sqlite3").strip()
            or "./data/chat_history.sqlite3"
        ),
        admin_username=os.getenv("ADMIN_USERNAME", "").strip(),
        admin_password=os.getenv("ADMIN_PASSWORD", ""),
    )


def ensure_data_directory(settings: Settings | None = None) -> None:
    current = settings or get_settings()
    Path(current.chroma_path).mkdir(
        parents=True,
        exist_ok=True
    )
    Path(current.documents_path).mkdir(
        parents=True,
        exist_ok=True
    )
