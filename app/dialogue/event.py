# event.py (dialogue.event) records a passage of dialogue and action.

from datetime import datetime

from core.stage import Event
from core.stage.entity import HasActors
from core.stage.feature import Describe

from .actor import DialogueActor


class DialogueEvent(Event, HasActors[DialogueActor], Describe):

    def __init__(
        self,
        start: datetime,
        description: str,
        actors: list[DialogueActor],
        location: str | None = None,
    ) -> None:

        self._start = start
        self._description = description
        self._actors = actors.copy()
        self.location = location

    # --- Impl Event --- #

    def start(self) -> datetime:
        return self._start

    # --- Impl HasActors --- #

    @classmethod
    def actor_type(cls) -> type[DialogueActor]:
        return DialogueActor

    @property
    def actors(self) -> list[DialogueActor]:
        return self._actors.copy()

    # --- Impl Describe --- #

    @property
    def description(self) -> str:
        return self._description

