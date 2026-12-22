# time.py defines Time in the story

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Time:
    """Logical round and its in-story timestamp."""

    seq: int        # Logical round time
    time: datetime  # In-story datetime

    def advance(self, story_time: datetime) -> "Time":
        """Start the next round."""
        return Time(self.seq + 1, story_time)
