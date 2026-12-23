# world.py (stage.entity.world) defines the World protocol.
from typing import Protocol, runtime_checkable


@runtime_checkable
class World(Protocol):
    """Basic definition of the world"""

    @property
    def name(self) -> str:
        """Name of the world."""
        ...
