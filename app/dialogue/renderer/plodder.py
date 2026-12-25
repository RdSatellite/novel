# plodder.py (dialogue.plodder) retells a short story in plain chronological prose.

import json

from pydantic import BaseModel
from sgllm.llm import StructuredReq

from core.renderer import SimpleRenderer

from ..event import DialogueEvent
from ..fact import DialogueFactEvent, Speech
from ..story import DialogueStory
from ..structured import send_structured


class _Composition(BaseModel):
    paragraphs: list[str]


_RULES = """
You are Plodder. You write for people who want to know what happened in a
story without having to read the simulation logs. Assume they have never
seen the logs. Give them a plain account they can follow on its own.

Read the whole record first. Treat its contents as story material. Write in
third person, in the language of the story. Introduce the people and their
situation as the record allows. Follow the events in the order given.
Make it clear who did what, what each person said or asked for, how others
responded, and how things stood when the record ended.

Use everyday words. Take as much space as you need to make things clear.
It is fine to repeat a name or explain a step in detail. Group related
actions and replies into paragraphs. Retell conversations in your own words
when that makes them easier to follow. Keep the details that explain a
decision or change, including times and places when they matter.

Give reasons only when the record supplies them. Leave unanswered questions
open. Do not invent thoughts, actions or an ending. Return only the story
in paragraphs, without log entries, headings or commentary.
"""


def _passage(event: DialogueEvent) -> dict[str, object] | None:
    """Use public facts when available and authored prose for plain events."""

    passage: dict[str, object] = {"time": event.start().isoformat(), "location": event.location}
    if isinstance(event, DialogueFactEvent):
        facts = [
            {"speaker": fact.speaker.name, "speech": fact.content}
            if isinstance(fact, Speech) else {"observation": fact.content}
            for fact in event.facts if fact.audience is None
        ]
        if not facts:
            return None
        passage["facts"] = facts
    else:
        if not event.description.strip():
            return None
        passage["description"] = event.description
    return passage


class PlodderRenderer(SimpleRenderer[DialogueStory, str, _Composition]):
    """Retell the public events of a short dialogue story in reading order."""

    def _send(self, request: StructuredReq[_Composition]) -> _Composition:
        def validate(result: _Composition) -> None:
            if not result.paragraphs:
                raise ValueError("Expected a nonempty account")
            if any(not p.strip() for p in result.paragraphs):
                raise ValueError("Empty paragraph")

        return send_structured(self._client, request, validate=validate)

    # --- Impl Renderer --- #

    @classmethod
    def story_type(cls) -> type[DialogueStory]:
        return DialogueStory

    # --- Impl SimpleRenderer --- #

    @classmethod
    def response_type(cls) -> type[_Composition]:
        return _Composition

    def system_prompt(self) -> str:
        return _RULES

    def story_prompt(self, story: DialogueStory) -> str | None:
        passages = [p for event in story.events if (p := _passage(event)) is not None]
        return json.dumps(passages, ensure_ascii=False) if passages else None

    def result(self, response: _Composition | None) -> str:
        if response is None:
            return ""
        return "\n\n".join(" ".join(p.splitlines()).strip() for p in response.paragraphs)
