# store.py (dialogue.store) converts dialogue stories to and from JSON records.

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from core.store import json

from .actor import DialogueActor
from .event import DialogueEvent
from .fact import DialogueFactEvent
from .fact.record import FactRecord
from .story import DialogueStory
from .world import DialogueWorld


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
    facts: list[FactRecord] | None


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
                facts=([FactRecord.from_fact(f) for f in e.facts]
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
