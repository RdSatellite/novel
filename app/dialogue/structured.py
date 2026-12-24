# structured.py (dialogue.structured) gives some structured helpers.

import logging
from collections.abc import Callable

from pydantic import BaseModel
from sgllm.llm import StructuredLLM, StructuredReq


logger = logging.getLogger(__name__)


def send_structured[T: BaseModel](
    client: StructuredLLM,
    request: StructuredReq[T],
    validate: Callable[[T], None] | None = None,
) -> T:
    """Retry parsing or validation ValueErrors twice. Validators must be side-effect free."""

    name = request["schema"].__name__
    if logger.isEnabledFor(logging.DEBUG):
        for message in request["messages"]:
            logger.debug("[%s | Request] %s", name, message.format())

    attempt = 0
    while True:
        attempt += 1
        logger.debug("[%s | Attempt %d/3] Sending", name, attempt)
        phase = "parse"
        try:
            response = client.send_structured(request)
            if validate is not None:
                phase = "validation"
                validate(response)
        except ValueError as exc:
            logger.debug("[%s | Attempt %d/3] Failed %s: %s", name, attempt, phase,
                         exc if phase == "validation" else type(exc).__name__)
            if attempt == 3:
                logger.debug("[%s] All attempts failed", name)
                raise
            logger.warning("Invalid %s response (%s), retry %d/2", name, phase, attempt)
        else:
            logger.debug("[%s | Attempt %d/3] Accepted", name, attempt)
            return response
