# store.py (dialogue.store) converts dialogue stories to and from JSON records.

from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from core.store import json

from .actor import DialogueActor
from .event import DialogueEvent
from .fact import DialogueFactEvent, Observation, Speech
from .fact.record import _StoredFact as FactRecord
from .story import DialogueStory
from .world import DialogueWorld


class _StoredFact(FactRecord):
    duration: timedelta | None = None

    @classmethod
    def capture(cls, fact: Speech | Observation) -> "_StoredFact":
        duration = fact.duration if isinstance(fact, Observation) else None
        return cls(**FactRecord.from_fact(fact).model_dump(), duration=duration)

    def materialize(self, cast: dict[str, DialogueActor]) -> Speech | Observation:
        fact = super().materialize(cast)
        if self.duration is None:
            return fact
        if not isinstance(fact, Observation):
            raise ValueError("Only observations store a duration")
        return replace(fact, duration=self.duration)


class _Actor(BaseModel):
    tag: str
    name: str
    description: str


class _World(BaseModel):
    name: str
    description: str
    actors: list[_Actor]


class _Event(BaseModel):
    start: datetime
    location: str | None
    description: str
    actors: list[str]
    facts: list[_StoredFact] | None


class _Story(BaseModel):
    version: Literal[1]
    world: _World
    events: list[_Event]


def save(story: DialogueStory, path: Path) -> None:
    """Save the story, including restricted facts and their audiences."""
    record = _Story(
        version=1,
        world=_World(
            name=story.world.name,
            description=story.world.description,
            actors=[_Actor.model_validate(a, from_attributes=True) for a in story.world.actors],
        ),
        events=[
            _Event(
                start=e.start(),
                location=e.location,
                description=e.description,
                actors=[a.tag for a in e.actors],
                facts=([_StoredFact.capture(f) for f in e.facts]
                       if isinstance(e, DialogueFactEvent) else None),
            )
            for e in story
        ],
    )
    json.save(record.model_dump(mode="json"), path)


def load(path: Path) -> DialogueStory:
    """Rebuild all references to each actor from a single cast."""
    record = _Story.model_validate(json.load(path))
    actors = [DialogueActor(a.tag, a.name, a.description) for a in record.world.actors]
    story = DialogueStory(DialogueWorld(record.world.name, record.world.description, actors))
    cast = {a.tag: a for a in actors}
    for event in record.events:
        try:
            present = [cast[tag] for tag in event.actors]
        except KeyError as exc:
            raise ValueError(f"Unknown event actor {exc.args[0]!r}") from exc
        if event.facts is None:
            story.append(DialogueEvent(event.start, event.description, present, event.location))
        else:
            facts = [fact.materialize(cast) for fact in event.facts]
            story.append(DialogueFactEvent(
                event.start, event.description, present, facts, event.location
            ))
    return story
