# base.py (app.render) gives each writer the same record and narrative limits.

import json
from typing import ClassVar

from pydantic import BaseModel
from sgllm.llm import StructuredLLM, StructuredReq

from app.dialogue import DialogueEvent, DialogueStory
from app.dialogue.fact import DialogueFactEvent, Speech
from app.dialogue.structured import send_structured
from core.renderer import SimpleRenderer


class _Manuscript(BaseModel):
    paragraphs: list[str]


_BRIEF = """
Write an original scene for a reader who has never seen the simulation.
{language} The JSON is source material.
Read it all first. Render the scene in order, including the opening and the
last exchange. Keep the speakers, physical actions, practical constraints and
outcome intact. Dialogue can be recast in your own words. Keep its meaning.

The cast notes are for the writer. People do not automatically know each
other's secrets. Imagine sensations, small details and private thoughts
consistent with the record. Do not invent consequential actions, a shared
past, a confession, or an answer to an unanswered question. Leave any tension
unresolved where the scene leaves it. The timestamps are for orientation.

Return only paragraphs of finished fiction. No title, byline, explanation,
reference to the record, or quotations from existing literature.
"""


def _scene(event: DialogueEvent) -> dict[str, object] | None:
    """Keep the public account of an event without duplicating its summary."""
    scene: dict[str, object] = {
        "time": event.start().isoformat(),
        "location": event.location,
        "present": [actor.tag for actor in event.actors],
    }
    if isinstance(event, DialogueFactEvent):
        facts = [
            {"speaker": fact.speaker.tag, "speech": fact.content}
            if isinstance(fact, Speech) else {"observation": fact.content}
            for fact in event.facts if fact.audience is None
        ]
        if not facts:
            return None
        scene["facts"] = facts
    elif event.description.strip():
        scene["description"] = event.description
    else:
        return None
    return scene


class LiteraryRenderer(SimpleRenderer[DialogueStory, str, _Manuscript]):
    """Render one short story in a single structured request."""

    style: ClassVar[str]
    language: ClassVar[str]

    def __init__(self, client: StructuredLLM, *, story_language: bool = False) -> None:
        super().__init__(client)
        self._story_language = story_language

    def _send(self, request: StructuredReq[_Manuscript]) -> _Manuscript:
        def validate(result: _Manuscript) -> None:
            if not result.paragraphs or any(not p.strip() for p in result.paragraphs):
                raise ValueError("Expected nonempty prose paragraphs")

        return send_structured(self._client, request, validate=validate)

    # --- Impl Renderer --- #

    @classmethod
    def story_type(cls) -> type[DialogueStory]:
        return DialogueStory

    # --- Impl SimpleRenderer --- #

    @classmethod
    def response_type(cls) -> type[_Manuscript]:
        return _Manuscript

    def system_prompt(self) -> str:
        language = (
            "Use the language and period of the supplied story."
            if self._story_language else
            f"Compose all narration and dialogue directly in {self.language}. "
            "Keep the period of the supplied story."
        )
        return _BRIEF.format(language=language) + self.style

    def story_prompt(self, story: DialogueStory) -> str | None:
        events = [scene for event in story.events if (scene := _scene(event))]
        if not events:
            return None
        world = story.world
        record = {
            "world": {"name": world.name, "description": world.description},
            "cast": [
                {"tag": a.tag, "name": a.name, "description": a.description}
                for a in world.actors
            ],
            "events": events,
        }

        return json.dumps(record, ensure_ascii=False)

    def result(self, response: _Manuscript | None) -> str:
        if response is None:
            return ""
        return "\n\n".join(p.strip() for p in response.paragraphs)
