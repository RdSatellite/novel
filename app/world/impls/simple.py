# simple.py defines the simplest dialogue world

from ..base import World
from ..character import Character, HasCharacters
from ...time import Time


class SimpleWorld(World, HasCharacters):
    """A dialogue world with fixed opending conditions and a replaceable cast."""

    def __init__(
        self,
        name: str,
        descriptions: str,
        start: Time, 
        opening: str,
        characters: list[Character] | None = None,
    ) -> None:
        self._name = name
        self._description = descriptions
        self._start = start
        self._opening = opening
        self._characters = list(characters) if characters is not None else []

    # --- Impl World --- #

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def start(self) -> Time:
        return self._start

    @property
    def opening(self) -> str:
        return self._opening

    # --- Impl HasCharacters --- #

    def get_characters(self) -> list[Character]:
        return self._characters.copy()

    def set_characters(self, characters: list[Character]) -> None:
        self._characters = characters.copy()