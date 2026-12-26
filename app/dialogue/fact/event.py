# event.py (dialogue.fact.event) groups facts from one passage of dialogue.

from collections.abc import Sequence
from datetime import datetime, timedelta

from sgllm.message import BaseMessage

from core.stage.binding import FactBinding
from core.stage.fact.base import FactEvent
from core.stage.fact.time import Elapse

from ..actor import DialogueActor
from ..event import DialogueEvent
from .narration import Narration
from .observation import Observation
from .speech import Speech
from .types import DialogueFact


class DialogueFactEvent(
    DialogueEvent,
    FactEvent,
    FactBinding[DialogueFact],
    Elapse,
):
    """DialogueEvent managed by facts."""

    def __init__(
        self,
        start: datetime,
        description: str,
        actors: list[DialogueActor],
        facts: Sequence[DialogueFact],
        location: str | None = None,
    ) -> None:
        super().__init__(start, description, actors, location)
        self._facts = tuple(facts)
        for fact in self._facts:
            if isinstance(fact, Narration):
                continue
            if isinstance(fact, Speech) and fact.speaker not in actors:
                raise ValueError("Speaker must belong to the scene")
            if fact.audience is not None and any(a not in actors for a in fact.audience):
                raise ValueError("Audience must belong to the scene")

    @classmethod
    def continuation(
        cls,
        previous: datetime,
        actors: list[DialogueActor],
        facts: Sequence[DialogueFact],
        location: str,
    ) -> "DialogueFactEvent":
        """Publish at the previous clock plus the realized facts' contributions."""

        public = [m.content or "" for fact in facts for m in fact.to_messages()]
        return cls(previous + cls._duration(facts), "\n".join(public), actors, facts, location)

    @staticmethod
    def _duration(facts: Sequence[Elapse]) -> timedelta:
        return sum((fact.elapse() for fact in facts), timedelta())

    def messages_for(self, observer: DialogueActor | None = None) -> list[BaseMessage]:
        """Return public messages by default, or a scene actor's view."""
        if observer is not None and observer not in self.actors:
            raise ValueError("Observer must belong to the scene")
        return [
            message
            for fact in self._facts
            for message in fact.to_messages(observer)
        ]

    # --- Impl FactEvent --- #

    @property
    def facts(self) -> list[DialogueFact]:
        return list(self._facts)

    # --- Impl FactBinding --- #

    @classmethod
    def fact_types(cls) -> tuple[type[Speech], type[Observation], type[Narration]]:
        return Speech, Observation, Narration

    # --- Impl Elapse --- #

    def elapse(self) -> timedelta:
        return self._duration(self._facts)
