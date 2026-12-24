# situation.py (narrator.gmc.situation) defines the scene and its state.

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable

from .role.participant import Participant


@runtime_checkable
class StateItem(Protocol):
    """An application-defined category of items tracked in a situation."""

    @classmethod
    def name(cls) -> str:
        """Name of this Item"""
        ...

type StateItemMap = dict[str, str]
"""Item name or tag to its current description."""

type State = dict[str, StateItemMap]
"""StateItem.name to the items in that category."""


@dataclass
class Situation:
    """Current situation of the story."""

    time: datetime
    location: str
    participants: list[Participant]
    state: State = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A later situation can revise an item without rewriting the previous one.
        self.state = {name: items.copy() for name, items in self.state.items()}
