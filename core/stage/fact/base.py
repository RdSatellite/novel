# base.py (stage.fact.base) gives basic definition of Fact

from abc import ABC
from typing import Protocol, runtime_checkable

from sgllm.message import BaseMessage
from ..entity.event import Event


@runtime_checkable
class Fact(Protocol):

    def to_messages(self) -> list[BaseMessage]:
        """Get messages form of this Fact."""
        ...


class FactEvent(Event, ABC):
    """Fact formed Event"""

    @property
    def facts(self) -> list[Fact]:
        """The facts contained in this Event."""
        ...
