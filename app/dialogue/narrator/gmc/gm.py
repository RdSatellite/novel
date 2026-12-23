# gm.py (dialogue.deepseek) is the DeepSeek impl of Dialogue GameMaster.

import json
import logging
from datetime import timedelta

from pydantic import BaseModel, Field
from sgllm.llm.provider.deepseek import DeepSeek
from sgllm.message import SystemMessage, UserMessage

from core.narrator.gmc.role import GameMaster, Participant
from core.narrator.gmc.situation import Situation
from core.stage import Event

from ...fact import DialogueFactEvent, Observation, Speech
from ...fact.record import FactRecord
from ...story import DialogueStory
from .participant import DeepSeekParticipant

logger = logging.getLogger(__name__)


class _Opening(BaseModel):
    location: str = Field(min_length=1)


class _Passage(_Opening):
    elapsed_seconds: int = Field(strict=True, ge=0)
    facts: list[FactRecord] = Field(min_length=1)


_RULES = """
Use the opening's language. At opening, infer only the location.
For a continuation, resolve the simultaneous intentions into one short scene.
Treat intentions as proposals. A speaker may be interrupted or stay silent.
Use the established history. Return only newly realized facts in reading order.
Stop when someone can respond. Report the resulting location and elapsed
seconds, accounting for time spent speaking or moving. Keep the cast present.
For speech, use the exact speaker tag and verbatim words without a name prefix.
For an observation, use a null speaker and describe an observable occurrence
in third person. Never include instructions, unspoken thoughts or private
motives as observations. Use null audience for public facts. For restricted
facts list only the actor tags allowed to perceive them. A speaker always
knows their own words. Never repeat restricted facts in a public observation.
"""


def _record(event: DialogueFactEvent) -> dict[str, object]:
    """Keep attribution and visibility in the GM's history."""
    return {
        "time": event.start().isoformat(),
        "facts": [FactRecord.from_fact(f).model_dump() for f in event.facts],
    }


def _trace_facts(label: str, event: DialogueFactEvent) -> None:
    if not logger.isEnabledFor(logging.DEBUG):
        return
    for index, fact in enumerate(event.facts):
        if not isinstance(fact, (Observation, Speech)):
            continue
        audience = "public" if fact.audience is None else [a.tag for a in fact.audience]
        kind = f"Speech | {fact.speaker.tag}" if isinstance(fact, Speech) else "Observation"
        logger.debug("[%s | Fact %d | %s | audience=%s] %s",
                     label, index, kind, audience, fact.content)


class DeepSeekGameMaster(GameMaster):

    def __init__(
        self,
        client: DeepSeek,
        story: DialogueStory,
        briefings: dict[str, str]
    ) -> None:
        
        # Verify event
        events = list(story)
        if len(events) != 1 or not isinstance(events[0], DialogueFactEvent):
            raise ValueError("Start with one authored DialogueFactEvent")

        self._client = client
        self._story = story
        self._event = events[0]
        self._stage: Situation | None = None

        # Init actors and participants
        actors = self._event.actors
        self._cast = {a.tag: a for a in actors}
        if not actors or len(self._cast) != len(actors) or self._cast.keys() != briefings.keys():
            raise ValueError("Provide one briefing per distinct opening actor")
        self._players: dict[str, Participant] = {
            tag: DeepSeekParticipant(client, actor.name, briefings[tag])
            for tag, actor in self._cast.items()
        }

    def _tag(self, participant: Participant) -> str:
        """Get tag of a participant."""
        for tag, player in self._players.items():
            if player is participant:
                return tag

        raise ValueError("Unknown dialogue participant")

    def _check(self, situation: Situation, event: Event) -> None:
        """Check whether situation and event are current."""
        if situation is not self._stage or event is not self._event:
            raise ValueError("Expected the current dialogue scene")

    def _request[T: _Opening](self, schema: type[T], **state: object) -> T:
        world = self._story.world
        history = []
        for event in self._story:
            if not isinstance(event, DialogueFactEvent):
                raise TypeError("Expected a story of dialogue fact events")
            history.append(_record(event))

        context = {
            "world": world.name,
            "setting": world.description,
            "cast": {
                tag: {"name": actor.name, "background": actor.description}
                for tag, actor in self._cast.items()
            },
            "story": history,
            **state,
        }
        return self._client.send_structured({
            "schema": schema,
            "messages": [
                SystemMessage(_RULES),
                UserMessage(json.dumps(context, ensure_ascii=False)),
            ],
        })

    def _publish(
        self, event: DialogueFactEvent, location: str
    ) -> tuple[Situation, DialogueFactEvent]:
        event.location = location
        self._stage = Situation(event.start(), location, list(self._players.values()))
        self._event = event
        return self._stage, event

    # --- Impl GameMaster --- #

    def initialize(self, **kwargs: object) -> tuple[Situation, DialogueFactEvent]:
        if kwargs or self._stage is not None:
            raise RuntimeError("Initialize once with no arguments")
        opening = self._request(_Opening, phase="opening")
        logger.debug("[Opening | %s | %s] %s", self._event.start(),
                     opening.location, self._event.description)
        _trace_facts("Opening", self._event)
        return self._publish(self._event, opening.location)

    def narrow(
        self, *, participant: Participant, situation: Situation, event: Event
    ) -> str:
        self._check(situation, event)
        actor = self._cast[self._tag(participant)]
        return "\n".join(m.format() for m in self._event.messages_for(actor))

    def resolve(
        self, *,
        situation: Situation,
        event: Event,
        desires: list[tuple[Participant, str]],
    ) -> tuple[Situation, DialogueFactEvent]:

        # 1. Check whether current event and received intensions
        self._check(situation, event)
        intentions = {self._tag(p): text for p, text in desires}
        if len(desires) != len(intentions) or intentions.keys() != self._players.keys():
            raise ValueError("Expected one intention per speaker")

        # 2. Pushes story
        turn = len(self._story.events)
        logger.debug("[Round %d | GM] Resolving intentions %s", turn,
                     json.dumps(intentions, ensure_ascii=False))
        passage = self._request(
            _Passage, phase="continuation", location=situation.location,
            intentions=intentions,
        )

        # 3. Resolve facts and next event
        facts = [item.materialize(self._cast) for item in passage.facts]
        public = [
            message.content or ""
            for fact in facts
            for message in fact.to_messages()
        ]
        next_event = DialogueFactEvent(
            start=event.start() + timedelta(seconds=passage.elapsed_seconds),
            description="\n".join(public),
            actors=list(self._cast.values()),
            facts=facts,
        )
        self._story.append(next_event)
        logger.debug("[Round %d | Resolution | %s | %s | +%ds] %s",
                     turn, next_event.start(), passage.location,
                     passage.elapsed_seconds, next_event.description)
        _trace_facts(f"Round {turn}", next_event)

        # 4. Continue to publish next event
        return self._publish(next_event, passage.location)
