import logging
import time
from collections.abc import Callable
from urllib.error import HTTPError, URLError


def urlopen_with_retry(
    open_url: Callable,
    request,
    *,
    timeout: float,
    service: str,
    logger: logging.Logger,
    attempts: int = 3,
):
    """Retry transient network failures without retrying client-side HTTP errors."""
    for attempt in range(1, attempts + 1):
        try:
            return open_url(request, timeout=timeout)
        except HTTPError as exc:
            if exc.code != 429 and not 500 <= exc.code < 600:
                raise
            error = exc
        except (URLError, TimeoutError) as exc:
            error = exc

        if attempt == attempts:
            raise error

        delay = min(0.25 * (2 ** (attempt - 1)), 1.0)
        logger.warning(
            "%s connection attempt %d/%d failed; retrying in %.2fs",
            service,
            attempt,
            attempts,
            delay,
        )
        time.sleep(delay)

    raise RuntimeError(f"{service} request failed after retries.")
