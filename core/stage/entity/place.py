# place.py (stage.entity.place) defines the Place in the story

from abc import ABC
from typing import Protocol, runtime_checkable

from ..feature import Describe, Tag


class Place(Describe, Tag, ABC):
    """The place in the game"""


@runtime_checkable
class HasPlaces[P: Place](Protocol):
    """This world contains places"""

    @property
    def places(self) -> list[P]:
        """Get the places in the world."""
        ...

