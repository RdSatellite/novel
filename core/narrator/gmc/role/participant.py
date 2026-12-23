# participant.py defines the Participant role in GMC loop.

from datetime import datetime
from typing import Callable, Protocol, runtime_checkable

from core.stage.entity import Event

from ..event import GMCEvent


@runtime_checkable
class Participant(Protocol):

    def _narrow(self, time: datetime, reveal: Callable[[], str]) -> Event:
        """Keep the original time and request only my account from the GM."""
        return GMCEvent(time, reveal())

    def perceive(self, *, event: Event) -> None:
        """Receive information about the world, constrained by one's own perspective."""
        ...

    def desire(self) -> str:
        """Express what one intends to accomplish under the current circumstances."""
        ...

    def experience(self, *, event: Event) -> None:
        """Internalize what actually happened, including the consequences of failed intentions."""
        ...
