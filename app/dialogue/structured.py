# structured.py (dialogue.structured) gives some structured helpers.

import logging

from pydantic import BaseModel
from sgllm.llm import StructuredLLM, StructuredReq


logger = logging.getLogger(__name__)


def send_structured[T: BaseModel](client: StructuredLLM, request: StructuredReq[T]) -> T:
    """Retry a failed structured response twice, preserving the final error."""

    for retry in (1, 2):
        try:
            return client.send_structured(request)
        except ValueError:
            logger.warning("Invalid %s response, retry %d/2", request["schema"].__name__, retry)

    return client.send_structured(request)
