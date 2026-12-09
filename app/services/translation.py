import json
import logging
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from app.config import get_settings
from app.services.http_client import urlopen_with_retry

logger = logging.getLogger(__name__)

def translate_text(text: str, target_language: str) -> str:
    """Translate text through the DeepL API."""
    if not text.strip():
        return text

    settings = get_settings()
    if not settings.deepl_api_key:
        raise RuntimeError(
            "DeepL translation requires DEEPL_API_KEY to be configured."
        )

    target = target_language.strip().upper()
    if not target:
        raise ValueError("A target language is required for translation.")

    request = Request(
        f"{settings.deepl_api_url}/v2/translate",
        data=urlencode({
            "text": text,
            "target_lang": target,
        }).encode("utf-8"),
        headers={
            "Authorization": f"DeepL-Auth-Key {settings.deepl_api_key}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    try:
        logger.info("Starting DeepL translation to %s", target)
        with urlopen_with_retry(
            urlopen,
            request,
            timeout=20,
            service="DeepL",
            logger=logger,
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(
            f"DeepL translation failed with HTTP {exc.code}."
        ) from exc
    except URLError as exc:
        raise RuntimeError("Could not connect to the DeepL translation API.") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("DeepL returned an invalid response.") from exc

    if not isinstance(payload, dict):
        raise TypeError("DeepL returned an invalid response.")
    translations = payload.get("translations")
    if not isinstance(translations, list) or not translations:
        raise RuntimeError("DeepL returned no translation.")
    first_translation = translations[0]
    if not isinstance(first_translation, dict):
        raise TypeError("DeepL returned an invalid translation.")
    translated_text = first_translation.get("text")
    if not isinstance(translated_text, str):
        raise TypeError("DeepL returned an invalid translation.")
    logger.info("DeepL translation completed to %s", target)
    return translated_text
