# speech.py (dialogue.fact.speech) records the words a speaker actually said.

from dataclasses import dataclass
from datetime import timedelta

from sgllm.message import AssistantMessage, BaseMessage, UserMessage

from core.stage.fact.base import Fact
from core.stage.fact.time import Elapse

from ..actor import DialogueActor


@dataclass(frozen=True)
class Speech(Fact, Elapse):
    """A speech fact."""

    speaker: DialogueActor
    content: str
    audience: tuple[DialogueActor, ...] | None = None

    # --- Impl Fact --- #

    def to_messages(self, observer: DialogueActor | None = None) -> list[BaseMessage]:
        if observer is self.speaker:
            return [AssistantMessage(self.content)]
        if self.audience is not None and observer not in self.audience:
            return []
        return [UserMessage(f"{self.speaker.name}: {self.content}")]

    # --- Impl Elapse --- #

    def elapse(self) -> timedelta:
        """
        Simulated speed elapse.

        Allow 15 characters per second, rounded up to whole seconds.
        """

        length = len(self.content.strip())
        return timedelta(seconds=(length+14)//15)

