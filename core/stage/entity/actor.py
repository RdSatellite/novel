# actor.py (stage.entity.actor) defines the existed actor in the world

from abc import ABC
from typing import Protocol, runtime_checkable

from ..feature import Describe, Tag


class Actor(Describe, Tag, ABC):
    """The actor in the game"""


@runtime_checkable
class HasActors[A: Actor](Protocol):
    """This world contains actors"""

    @property
    def actors(self) -> list[A]:
        """Get the actors in the world."""
        ...
