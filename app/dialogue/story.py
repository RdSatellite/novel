# story.py (dialogue.story) collects dialogue events in reading order.

from core.stage import StoryLog
from core.stage.binding import FactBinding

from .event import DialogueEvent
from .fact import DialogueFact, DialogueFactEvent, Narration, Observation, Speech
from .world import DialogueWorld


class DialogueStory(
    StoryLog[DialogueWorld, DialogueEvent],
    FactBinding[DialogueFact],
):

    def append(self, event: DialogueEvent) -> None:
        """Append an event."""
        cast = self.world.actors
        for actor in event.actors:
            if actor not in cast:
                raise ValueError(f"Actor outside this world: {actor.tag}")
        super().append(event)

    # --- Impl Story --- #

    @classmethod
    def world_type(cls) -> type[DialogueWorld]:
        return DialogueWorld

    @classmethod
    def event_types(cls) -> tuple[type[DialogueFactEvent], type[DialogueEvent]]:
        return DialogueFactEvent, DialogueEvent

    # --- Impl FactBinding --- #

    @classmethod
    def fact_types(cls) -> tuple[type[Speech], type[Observation], type[Narration]]:
        return DialogueFactEvent.fact_types()   # use FactEvent fact types.


