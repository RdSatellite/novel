# event.py (dialogue.fact.event) groups facts from one passage of dialogue.

from collections.abc import Sequence
from datetime import datetime

from sgllm.message import BaseMessage

from core.stage.fact.base import Fact, FactEvent

from ..actor import DialogueActor
from ..event import DialogueEvent
from .observation import Observation
from .speech import Speech


class DialogueFactEvent(DialogueEvent, FactEvent):
    """DialogueEvent managed by facts."""

    def __init__(
        self,
        start: datetime,
        description: str,
        actors: list[DialogueActor],
        facts: Sequence[Speech | Observation],
        location: str | None = None,
    ) -> None:
        super().__init__(start, description, actors, location)
        self._facts = tuple(facts)
        for fact in self._facts:
            if isinstance(fact, Speech) and fact.speaker not in actors:
                raise ValueError("Speaker must belong to the scene")
            if fact.audience is not None and any(a not in actors for a in fact.audience):
                raise ValueError("Audience must belong to the scene")

    def messages_for(self, observer: DialogueActor) -> list[BaseMessage]:
        if observer not in self.actors:
            raise ValueError("Observer must belong to the scene")
        return [
            message
            for fact in self._facts
            for message in fact.to_messages(observer)
        ]

    # --- Impl FactEvent --- #

    @property
    def facts(self) -> list[Fact]:
        return list(self._facts)
