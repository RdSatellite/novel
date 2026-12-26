# record.py (dialogue.fact.record) represents dialogue facts using actor tags.

from datetime import timedelta
from typing import Literal, Self, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.stage.fact.base import Fact

from ..actor import DialogueActor
from .narration import Narration
from .observation import Observation
from .speech import Speech
from .types import DialogueFact


class _StoredFact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["speech", "observation", "narration"]
    content: str = Field(min_length=1)
    speaker: str | None
    audience: list[str] | None
    seconds: int | None = Field(
        default=None, strict=True, ge=0, le=timedelta.max // timedelta(seconds=1),
        exclude_if=lambda v: v is None,
    )

    @model_validator(mode="after")
    def validate_interval(self) -> Self:
        if self.kind == "narration":
            if self.speaker is not None or self.audience is not None or self.seconds is None:
                raise ValueError("Narration requires seconds and null speaker and audience")
        elif self.seconds is not None:
            raise ValueError("Only narration may declare seconds")
        return self

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Empty fact content")
        return value

    def validate_cast(self, cast: dict[str, DialogueActor]) -> None:
        """Check all actor references without creating a fact."""
        if self.audience is not None and not set(self.audience) <= cast.keys():
            raise ValueError("Unknown audience tag")
        if self.kind == "speech":
            if self.speaker is None or self.speaker not in cast:
                raise ValueError("Speech requires a known speaker tag")
        elif self.speaker is not None:
            raise ValueError("An observation cannot have a speaker")

    def materialize(self, cast: dict[str, DialogueActor]) -> DialogueFact:
        """Resolve actor tags to the original cast members."""
        self.validate_cast(cast)
        audience = None if self.audience is None else tuple(cast[tag] for tag in self.audience)
        if self.speaker is not None:
            return Speech(cast[self.speaker], self.content, audience)
        if self.kind == "narration":
            assert self.seconds is not None
            return Narration(self.content, timedelta(seconds=self.seconds))
        return Observation(self.content, audience)

    @classmethod
    def from_fact(cls, fact: Fact) -> "_StoredFact":
        if isinstance(fact, Narration):
            return cls(kind="narration", content=fact.content, speaker=None, audience=None,
                       seconds=int(fact.duration.total_seconds()))
        if not isinstance(fact, (Speech, Observation)):
            raise TypeError("Unsupported dialogue fact")
        return cls(
            kind="speech" if isinstance(fact, Speech) else "observation",
            speaker=fact.speaker.tag if isinstance(fact, Speech) else None,
            content=fact.content,
            audience=None if fact.audience is None else [a.tag for a in fact.audience],
        )


def reader_facts(
    facts: Sequence[DialogueFact], *, use_tags: bool,
) -> list[dict[str, object]]:
    """Keep narration and public facts in reading order for the prose renderers."""
    records: list[dict[str, object]] = []
    for fact in facts:
        if isinstance(fact, Narration):
            records.append({"narration": fact.content, "seconds": int(fact.duration.total_seconds())})
        elif fact.audience is None:
            if isinstance(fact, Speech):
                speaker = fact.speaker.tag if use_tags else fact.speaker.name
                records.append({"speaker": speaker, "speech": fact.content})
            else:
                records.append({"observation": fact.content})
    return records
