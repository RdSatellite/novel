# thing.py (stage.entity.thing) defines the Thing in the world

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from ..feature import Describe, Tag


class Thing(Describe, Tag, ABC):
    """The thing in the game"""


@runtime_checkable
class HasThings[T: Thing](Protocol):
    """This world contains things"""

    @classmethod
    @abstractmethod
    def thing_type(cls) -> type[T]:
        """Return the thing class supported by this collection."""
        ...

    @property
    def things(self) -> list[T]:
        """Get the things in the world."""
        ...
