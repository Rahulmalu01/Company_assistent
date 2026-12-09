import logging
from functools import lru_cache

from langchain_openai import ChatOpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_chat_model() -> ChatOpenAI:
    """Initialize Azure OpenAI chat model."""
    settings = get_settings()
    required = {
        "AZURE_OPENAI_BASE_URL": settings.base_url,
        "AZURE_OPENAI_API_KEY": settings.api_key,
        "AZURE_OPENAI_DEPLOYMENT": settings.chat_deployment,
    }
    missing = [
        key
        for key, value in required.items()
        if not value
        or "your-resource" in value.casefold()
        or value.casefold().startswith(("your-", "replace-"))
    ]
    if missing:
        raise RuntimeError("Missing .env settings: " + ", ".join(missing))

    logger.info("Initializing Azure OpenAI chat client")
    return ChatOpenAI(
        model=settings.chat_deployment,
        base_url=settings.base_url,
        api_key=settings.api_key,
        use_responses_api=True,
        temperature=0.2,
        timeout=30,
        max_retries=2,
    )
