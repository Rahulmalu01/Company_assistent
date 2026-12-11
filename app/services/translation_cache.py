import hashlib
import logging
from functools import lru_cache

from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.config import get_settings
from app.services.translation import translate_text

logger = logging.getLogger(__name__)
COLLECTION_NAME = "translations"


@lru_cache(maxsize=2)
def _get_mongo_client(uri: str) -> MongoClient:
    return MongoClient(uri, serverSelectionTimeoutMS=5000)


def _get_collection():
    settings = get_settings()
    if not settings.mongodb_uri:
        raise RuntimeError(
            "MongoDB translation caching requires MONGODB_URI to be configured."
        )
    return _get_mongo_client(settings.mongodb_uri)[
        settings.mongodb_database
    ][COLLECTION_NAME]


def _cache_key(text: str, target_language: str) -> str:
    value = f"{target_language}\0{text}".encode()
    return hashlib.sha256(value).hexdigest()


def get_cached_translation(text: str, target_language: str) -> str:
    """Return a persisted translation, calling DeepL only for cache misses."""
    if not text.strip():
        return text

    target = target_language.strip().upper()
    if not target:
        raise ValueError("A target language is required for translation.")

    key = _cache_key(text, target)
    collection = _get_collection()
    try:
        cached = collection.find_one({"_id": key})
    except PyMongoError as exc:
        logger.exception("MongoDB translation cache lookup failed")
        raise RuntimeError(
            "MongoDB translation cache is unavailable."
        ) from exc

    if cached is not None:
        translated = cached.get("translated_text")
        if not isinstance(translated, str):
            raise TypeError("MongoDB contains an invalid cached translation.")
        logger.info("Translation cache hit; language=%s", target)
        return translated

    translated = translate_text(text, target)
    try:
        collection.insert_one({
            "_id": key,
            "target_language": target,
            "translated_text": translated,
        })
    except DuplicateKeyError:
        try:
            cached = collection.find_one({"_id": key})
        except PyMongoError as exc:
            logger.exception(
                "MongoDB translation cache lookup failed after a duplicate insert"
            )
            raise RuntimeError(
                "MongoDB translation cache is unavailable."
            ) from exc
        translated = cached.get("translated_text") if cached else None
        if not isinstance(translated, str):
            raise TypeError(
                "MongoDB could not return a concurrently cached translation."
            )
        return translated
    except PyMongoError as exc:
        logger.exception("MongoDB translation cache insert failed")
        raise RuntimeError(
            "MongoDB translation cache is unavailable."
        ) from exc

    logger.info("Translation cached; language=%s", target)
    return translated
