# base.py (stage.fact.base) defines facts and their ordered projection into messages.

from abc import ABC, abstractmethod
from typing import Protocol, Sequence, runtime_checkable

from sgllm.message import BaseMessage

from ..entity.event import Event


@runtime_checkable
class Fact(Protocol):
    """Atomic fact in the story."""

    def to_messages(self) -> list[BaseMessage]:
        """Return messages visible to observer actor, or public if omitted."""
        ...


class FactEvent(Event, ABC):
    """Events that consists of facts."""

    @property
    def facts(self) -> Sequence[Fact]:
        """The facts contained in this Event."""
        ...
