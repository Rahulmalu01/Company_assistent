
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import (
    get_settings,
    ensure_data_directory
)


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Initialize local Hugging Face embeddings."""

    settings = get_settings()

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        },
    )


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """Initialize persistent ChromaDB."""

    settings = get_settings()

    ensure_data_directory(settings)

    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_path,
    )
