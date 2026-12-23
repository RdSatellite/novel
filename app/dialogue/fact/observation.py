# observation.py (dialogue.fact.observation) records an observable occurrence.

from dataclasses import dataclass

from sgllm.message import BaseMessage, SystemMessage

from core.stage.fact.base import Fact

from ..actor import DialogueActor


@dataclass(frozen=True)
class Observation(Fact):
    """An actor's observation."""

    content: str
    audience: tuple[DialogueActor, ...] | None = None

    # --- Impl Fact --- #

    def to_messages(self, observer: DialogueActor | None = None) -> list[BaseMessage]:
        if self.audience is not None and observer not in self.audience:
            return []
        return [SystemMessage(self.content)]
