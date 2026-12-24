# observation.py (dialogue.fact.observation) records an observable occurrence.

from dataclasses import dataclass
from datetime import timedelta

from sgllm.message import BaseMessage, SystemMessage

from core.stage.fact.base import Fact
from core.stage.fact.time import Elapse

from ..actor import DialogueActor


@dataclass(frozen=True)
class Observation(Fact, Elapse):
    """An actor's observation."""

    content: str
    audience: tuple[DialogueActor, ...] | None = None
    duration: timedelta = timedelta()

    def __post_init__(self) -> None:
        if self.duration < timedelta():
            raise ValueError("Negative observation duration")

    # --- Impl Fact --- #

    def to_messages(self, observer: DialogueActor | None = None) -> list[BaseMessage]:
        if self.audience is not None and observer not in self.audience:
            return []
        return [SystemMessage(self.content)]

    # --- Impl Elapse --- #

    def elapse(self) -> timedelta:
        """Extra time this observation contributes to its scene."""

        return self.duration


