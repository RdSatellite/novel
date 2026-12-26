# package fact (dialogue.fact) represents dialogue events as messages for each actor.

from .event import DialogueFactEvent
from .narration import Narration
from .observation import Observation
from .speech import Speech
from .types import DialogueFact

__all__ = ["DialogueFact", "DialogueFactEvent", "Narration", "Observation", "Speech"]
