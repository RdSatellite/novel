# story.py (dialogue.story) collects dialogue events in reading order.

from collections.abc import Iterator

from core.stage import Event, Story

from .event import DialogueEvent
from .world import DialogueWorld


class DialogueStory(Story):
    def __init__(self, world: DialogueWorld) -> None:
        self._world = world
        self._events: list[DialogueEvent] = []

    def append(self, event: DialogueEvent) -> None:
        cast = self._world.actors
        for actor in event.actors:
            if actor not in cast:
                raise ValueError(f"Actor outside this world: {actor.tag}")
        self._events.append(event)

    def __iter__(self) -> Iterator[DialogueEvent]:
        return iter(self._events)

    # --- Impl Story --- #

    @property
    def world(self) -> DialogueWorld:
        return self._world

    @property
    def events(self) -> list[Event]:
        return list(self._events)
