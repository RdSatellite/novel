# participant.py defines the participant of the game

from typing import Callable, Protocol, runtime_checkable

from ..event import WorldEvent
from ..time import Time


@runtime_checkable
class Participant(Protocol):

    def _narrow(self, time: Time, reveal: Callable[[], str]) -> WorldEvent:
        """Keep the original time and request only my account from the GM."""
        return WorldEvent(time, reveal())

    def perceive(self, *, event: WorldEvent) -> None:
        """Receive information about the world, constrained by one's own perspective."""
        ...

    def desire(self) -> str:
        """Express what one intends to accomplish under the current circumstances."""
        ...

    def experience(self, *, event: WorldEvent) -> None:
        """Internalize what actually happened, including the consequences of failed intentions."""
        ...
