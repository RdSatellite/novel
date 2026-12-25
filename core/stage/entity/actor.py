# actor.py (stage.entity.actor) defines the existed actor in the world

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from ..feature import Describe, Tag


class Actor(Describe, Tag, ABC):
    """The actor in the game"""


@runtime_checkable
class HasActors[A: Actor](Protocol):
    """This world contains actors"""

    @classmethod
    @abstractmethod
    def actor_type(cls) -> type[A]:
        """Return the actor class supported by this collection."""
        ...

    @property
    def actors(self) -> list[A]:
        """Get the actors in the world."""
        ...
