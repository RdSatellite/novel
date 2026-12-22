# character.py (world.character) defines the existed character in the world

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class Character:
    """The characters in the game"""
    name: str
    description: str


@runtime_checkable
class HasCharacters(Protocol):
    """This world contains characters"""

    @property
    def characters(self) -> list[Character]:
        """Get the characters in the world."""
        return self.get_characters()

    def get_characters(self) -> list[Character]:
        """Get the characters in the world.""" 
        ...

    def set_characters(self, characters: list[Character]) -> None:
        """Set the characters in the world."""
        ...