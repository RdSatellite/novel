# types.py (dialogue.fact) defines the facts a dialogue event can contain.

from .narration import Narration
from .observation import Observation
from .speech import Speech


type DialogueFact = Speech | Observation | Narration
