# event.py give events definition in the World.

from datetime import datetime
from typing import Protocol, runtime_checkable


@runtime_checkable
class Event(Protocol):
    """What unfolds together in one scene."""

    def start(self) -> datetime:
        """Start time of this event."""
        ...
