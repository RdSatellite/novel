# event.py defines the Event in the story

from dataclasses import dataclass

from .time import Time


@dataclass
class WorldEvent:
    """What unfolds together in one scene."""

    time: Time
    description: str
