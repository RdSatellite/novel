# package dialogue defines Dialogue Novels

from .actor import DialogueActor
from .event import DialogueEvent
from .story import DialogueStory
from .world import DialogueWorld

__all__ = ["DialogueActor", "DialogueEvent", "DialogueStory", "DialogueWorld"]
