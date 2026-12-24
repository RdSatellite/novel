# record.py (dialogue.fact.record) represents dialogue facts using actor tags.

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.stage.fact.base import Fact

from ..actor import DialogueActor
from .observation import Observation
from .speech import Speech


class _StoredFact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["speech", "observation"]
    content: str = Field(min_length=1)
    speaker: str | None
    audience: list[str] | None

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Empty fact content")
        return value

    def materialize(self, cast: dict[str, DialogueActor]) -> Speech | Observation:
        """Resolve actor tags to the original cast members."""

        audience = None
        if self.audience is not None:
            if not set(self.audience) <= cast.keys():
                raise ValueError("Unknown audience tag")
            audience = tuple(cast[tag] for tag in self.audience)

        if self.kind == "speech":
            if self.speaker is None or self.speaker not in cast:
                raise ValueError("Speech requires a known speaker tag")
            return Speech(cast[self.speaker], self.content, audience)
        if self.speaker is not None:
            raise ValueError("An observation cannot have a speaker")
        return Observation(self.content, audience)

    @classmethod
    def from_fact(cls, fact: Fact) -> "_StoredFact":
        if not isinstance(fact, (Speech, Observation)):
            raise TypeError("Unsupported dialogue fact")
        return cls(
            kind="speech" if isinstance(fact, Speech) else "observation",
            speaker=fact.speaker.tag if isinstance(fact, Speech) else None,
            content=fact.content,
            audience=None if fact.audience is None else [a.tag for a in fact.audience],
        )
