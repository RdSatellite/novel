# story.py (stage.entity.story) defines an ordered history of events in a world.

from typing import Iterator, Sequence, Protocol, runtime_checkable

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
    def events(self) -> Sequence[Event]:
        """Get events of this story."""
        ...

    @property
    def opening(self) -> Event | None: 
        """Get the opening event of the story."""
        ...

    @property
    def latest(self) -> Event | None:
        """Get the latest event of the story."""
        ...


class StoryLog[W: World, E: Event](Story):
    """An optional opening and all later events share one ordered history."""

    def __init__(self, world: W, opening: E | None = None) -> None:

        self._world = world
        self._events: list[E] = []
        if opening is not None:
            self.append(opening)

    # --- List ops --- #

    def append(self, event: E) -> None:
        self._events.append(event)

    def __iter__(self) -> Iterator[E]:
        return iter(self._events)

    def __len__(self) -> int:
        return len(self._events)

    # --- Impl Story --- #

    @property
    def world(self) -> W:
        return self._world

    @property
    def events(self) -> list[E]:
        return self._events.copy()

    @property
    def opening(self) -> E | None:
        return self._events[0] if self._events else None

    @property
    def latest(self) -> E | None:
        return self._events[-1] if self._events else None
