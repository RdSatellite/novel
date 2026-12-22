# gm.py (role.gm) defines the Game Master

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .participant import Participant
from ..event import WorldEvent

if TYPE_CHECKING:
    from ..situation import Situation


@runtime_checkable
class GameMaster(Protocol):

    def initialize(self, **kwargs: object) -> tuple[Situation, WorldEvent]:
        """Establish the opening scene."""
        ...

    def narrow(
        self, *,
        participant: Participant,
        situation: Situation,
        event: WorldEvent,
    ) -> str:
        """Return only the objective facts available to this participant."""
        ...

    def resolve(
        self, *,
        situation: Situation,
        event: WorldEvent,
        desires: list[tuple[Participant, str]],
    ) -> tuple[Situation, WorldEvent]:
        """Determine how the world unfolds."""
        ...
