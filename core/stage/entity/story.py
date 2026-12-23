# story.py (stage.entity.story) defines the story, a collection of Event

from typing import Protocol, runtime_checkable

from .event import Event
from .world import World

@runtime_checkable
class Story(Protocol):
    """A story, collection of events."""

    @property
    def world(self) -> World:
        """Get the World this story happens in."""
        ...

    @property
    def events(self) -> list[Event]:
        """Get events of this story."""
        ...
    