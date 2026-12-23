# situation.py defines the Scene situation for gmc loop context

from dataclasses import dataclass
from datetime import datetime

from .role.participant import Participant


@dataclass
class Situation:
    """Where the scene takes place and who is present."""

    time: datetime
    location: str
    participants: list[Participant]
