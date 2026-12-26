# narration.py (dialogue.fact) records developments known to the narrator.

from dataclasses import dataclass
from datetime import timedelta

from sgllm.message import BaseMessage, SystemMessage

from core.stage.fact.base import Fact
from core.stage.fact.time import Elapse

from ..actor import DialogueActor


@dataclass(frozen=True)
class Narration(Fact, Elapse):
    """A realized interval with a reader-facing account of what changed."""

    content: str
    duration: timedelta

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError("Empty narration")
        if self.duration < timedelta() or self.duration.microseconds:
            raise ValueError("Narration requires nonnegative whole seconds")

    # --- Impl Fact --- #

    def to_messages(self, observer: DialogueActor | None = None) -> list[BaseMessage]:
        """The GM supplies each actor's experience when narrowing the event."""
        return [SystemMessage(self.content)] if observer is None else []

    # --- Impl Elapse --- #

    def elapse(self) -> timedelta:
        return self.duration
