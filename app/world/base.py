from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from ..time import Time
from .character import Character


@runtime_checkable
class World(Protocol):
    """Basic definition of the world"""

    @property
    def name(self) -> str:
        """Name of the story world"""
        ...

    @property
    def description(self) -> str:
        """Description of the world"""
        ...

    @property
    def start(self) -> Time:
        """When the story is started"""
        ...

    @property
    def opening(self) -> str:
        """The opening story of this world"""
        ...
