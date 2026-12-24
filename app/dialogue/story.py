# story.py (dialogue.story) collects dialogue events in reading order.

from collections.abc import Iterator

from core.stage import StoryLog

from .event import DialogueEvent
from .world import DialogueWorld


class DialogueStory(StoryLog[DialogueWorld, DialogueEvent]):

    def append(self, event: DialogueEvent) -> None:
        """Append an event."""
        cast = self.world.actors
        for actor in event.actors:
            if actor not in cast:
                raise ValueError(f"Actor outside this world: {actor.tag}")
        super().append(event)

