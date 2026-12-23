# descriptive.py defines the description feature

from typing import Protocol, runtime_checkable


@runtime_checkable
class Describe(Protocol):
    """The entity has an objective description."""

    @property
    def description(self) -> str:
        """Objective description of this entity."""
        ...
