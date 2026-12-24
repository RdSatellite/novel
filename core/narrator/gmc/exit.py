# exit.py (narrator.gmc.exit) defines when to leave the GMC loop

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from core.stage.entity import Event

from .situation import Situation


@dataclass(frozen=True)
class ExitReason:
    """A stable code and a human-readable explanation for stopping the loop."""

    code: str
    description: str


@runtime_checkable
class ExitNode(Protocol):
    """Evaluate the published scene after participants experience the event."""

    def evaluate(
        self,
        *,
        situation: Situation,
        event: Event,
        step: int
    ) -> ExitReason | None:
        """
        Return a reason to stop or None to continue.
        
        You may stop at these cases:

        1. Maximum steps exceeded
        2. The story moves out of you defined world (places, anywhat).
        3. Your expected Ending

        Step counts completed GMC rounds, excluding the opening.
        Treat the sitation and event as read-only. Let evaluation errors propagate.
        """
        ...
