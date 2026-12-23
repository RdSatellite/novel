# gm.py (gmc.role.gm) defines the GameMaster role in GMC loop

from typing import Protocol, runtime_checkable

from core.stage.entity import Event

from ..situation import Situation
from .participant import Participant


@runtime_checkable
class GameMaster(Protocol):

    def initialize(self, **kwargs: object) -> tuple[Situation, Event]:
        """Establish the opening scene."""
        ...

    def narrow(
        self, *,
        participant: Participant,
        situation: Situation,
        event: Event,
    ) -> str:
        """Return only the objective facts available to this participant."""
        ...

    def resolve(
        self, *,
        situation: Situation,
        event: Event,
        desires: list[tuple[Participant, str]],
    ) -> tuple[Situation, Event]:
        """Determine how the world unfolds."""
        ...
