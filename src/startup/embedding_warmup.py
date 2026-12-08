"""One embedding call before the API takes traffic.

The lifespan runs this before uvicorn opens its port, so Cloud Run sends a new revision traffic only
after it. It never stops the start: a failure or a timeout is logged and the API serves anyway.
"""

import asyncio
import logging
import time

from src.config import settings
from src.embedding_client import embedding_client

logger = logging.getLogger(__name__)

WARM_TEXT = "warm up"


async def warm_embedding_client(timeout_s: float | None = None) -> bool:
    """Embed one short text within ``timeout_s`` (EMBEDDING_WARM_TIMEOUT_S). True when it
    answered; False, with a warning, on a timeout or an error."""
    timeout_s = settings.EMBEDDING.WARM_TIMEOUT_S if timeout_s is None else timeout_s
    t0 = time.perf_counter()
    try:
        await asyncio.wait_for(embedding_client.embed(WARM_TEXT), timeout_s)
    except Exception as e:  # noqa: BLE001 (a timeout included): the API starts anyway
        logger.warning(
            "embedding warm-up: %s after %.0f ms (limit %.0f s); serving anyway",
            type(e).__name__, (time.perf_counter() - t0) * 1000, timeout_s,
        )
        return False
    logger.info("embedding warm-up: ok in %.0f ms", (time.perf_counter() - t0) * 1000)
    return True
