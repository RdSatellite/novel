# package role defines the Roles in GMC loop

from .participant import Participant
from .gm import GameMaster
from .observer import Observer

__all__ = ["GameMaster", "Observer", "Participant"]
