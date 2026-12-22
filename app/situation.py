# situation.py defines the meta of current state.

from dataclasses import dataclass

from .role import Participant
from .time import Time


@dataclass
class Situation:
    """Where the scene takes place and who is present."""

    time: Time
    location: str
    participants: list[Participant]
