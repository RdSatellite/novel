from dataclasses import dataclass
from datetime import datetime

from core.stage.entity import Event


@dataclass(frozen=True)
class GMCEvent(Event):
    time: datetime
    text: str

    def start(self) -> datetime:
        return self.time

    def description(self) -> str:
        return self.text
