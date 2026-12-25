# simple.py (renderer.simple) renders a story with one structured request.

from abc import abstractmethod

from pydantic import BaseModel
from sgllm.llm import StructuredLLM, StructuredReq
from sgllm.message import SystemMessage, UserMessage

from core.stage import Story

from .base import Renderer


class SimpleRenderer[S: Story, R, T: BaseModel](Renderer[S, R]):
    """Turn a story into one prompt pair and convert the structured reply to R."""

    def __init__(self, client: StructuredLLM) -> None:
        self._client = client

    @classmethod
    @abstractmethod
    def response_type(cls) -> type[T]:
        """Declare the schemerequested from the model."""
        ...

    @abstractmethod
    def system_prompt(self) -> str:
        """Give the writer its instructions."""
        ...

    @abstractmethod
    def story_prompt(self, story: S) -> str | None:
        """Select and serialize the story material, or return None to skip the call."""
        ...

    @abstractmethod
    def result(self, response: T | None) -> R:
        """Produce the final result. None means there was no material to render."""
        ...

    def _send(self, request: StructuredReq[T]) -> T:
        """Override to apply application-specific validation or retries."""
        return self._client.send_structured(request)

    # --- Impl Renderer --- #

    @classmethod
    @abstractmethod
    def story_type(cls) -> type[S]:
        """Return the story class supported by this renderer."""
        ...

    def render(self, story: S) -> R:
        content = self.story_prompt(story)
        if content is None:
            return self.result(None)

        request: StructuredReq[T] = {
            "schema": self.response_type(),
            "messages": [SystemMessage(self.system_prompt()), UserMessage(content)],
        }

        return self.result(self._send(request))
