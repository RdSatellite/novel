# time.py (stage.fact.time) defines how a fact reports its duration.

from dataclasses import dataclass
from datetime import timedelta
from typing import Protocol, runtime_checkable

from sgllm.message import BaseMessage, SystemMessage

from .base import Fact


@runtime_checkable
class Elapse(Protocol):
    """This fact consumes time."""

    def elapse(self) -> timedelta:
        """Return the time consumed by this fact."""
        ...


# the following is an example usage


@dataclass(frozen=True)
class Pause(Fact, Elapse):
    """A pause in the scene with a known duration."""

    duration: timedelta

    def __post_init__(self) -> None:
        if self.duration < timedelta():
            raise ValueError("A pause cannot have a negative duration")

    # --- Impl Fact --- #

    def to_messages(self) -> list[BaseMessage]:
        seconds = self.duration.total_seconds()
        unit = "second" if seconds == 1 else "seconds"
        return [SystemMessage(f"A pause lasts {seconds:g} {unit}.")]

    # --- Impl Elapse --- #

    def elapse(self) -> timedelta:
        return self.duration

