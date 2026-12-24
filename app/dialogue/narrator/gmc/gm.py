# gm.py (dialogue.deepseek) is the DeepSeek impl of Dialogue GameMaster.

import json
import logging
from datetime import timedelta

from pydantic import BaseModel, Field
from sgllm.llm.provider.deepseek import DeepSeek
from sgllm.message import SystemMessage, UserMessage

from core.narrator.gmc.role import GameMaster, Participant
from core.narrator.gmc.situation import Situation, State
from core.stage import Event

from ...fact import DialogueFactEvent, Speech
from ...fact.record import _StoredFact
from ...fact.time import time_facts
from ...story import DialogueStory
from ...structured import send_structured
from .participant import DeepSeekParticipant
from .state_agent import reconcile

logger = logging.getLogger(__name__)


class _Passage(BaseModel):
    location: str = Field(min_length=1)
    facts: list[_StoredFact] = Field(min_length=1)


_RULES = """
Use the opening's language. Resolve the simultaneous intentions into one short scene.
Treat intentions as proposals. A speaker may be interrupted or stay silent.
Use the established history. Return only newly realized facts in reading order.
Stop when someone can respond. Report the resulting location. Keep the cast present.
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
        "location": event.location,
        "facts": [_StoredFact.from_fact(f).model_dump() for f in event.facts],
    }


def _trace_facts(label: str, event: DialogueFactEvent) -> None:
    """Debug logger of happening Facts in the story."""
    if not logger.isEnabledFor(logging.DEBUG):
        return
    for index, fact in enumerate(event.facts):
        audience = "public" if fact.audience is None else [a.tag for a in fact.audience]
        kind = f"Speech | {fact.speaker.tag}" if isinstance(fact, Speech) else "Observation"
        logger.debug("[%s | Fact %d | %s | audience=%s | +%gs] %s",
                    label, index, kind, audience, fact.elapse().total_seconds(), fact.content)


class DeepSeekGameMaster(GameMaster):

    def __init__(
        self,
        client: DeepSeek,
        story: DialogueStory,
        briefings: dict[str, str],
        *,
        initial_state: State | None = None,
    ) -> None:

        # Verify event
        opening = story.opening
        if len(story) != 1 or not isinstance(opening, DialogueFactEvent):
            raise ValueError("Start with one authored DialogueFactEvent")
        if not opening.location:
            raise ValueError("Provide the opening location")

        self._client = client
        self._story = story
        self._stage: Situation | None = None
        self._initial_state = initial_state or {}

        # Init actors and participants
        actors = opening.actors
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
        if situation is not self._stage or event is not self._story.latest:
            raise ValueError("Expected the current dialogue scene")

    def _request(self, situation: Situation, intentions: dict[str, str]) -> _Passage:
        """
        Build request and pushes the story.

        Args:
            situation: the scene immediately before resolution.
            intentions: current actors' intentions.

        Returns:
            _Passage
        """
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
            "location": situation.location,
            "state": situation.state,
            "intentions": intentions,
        }

        def validate(passage: _Passage) -> None:
            for fact in passage.facts:
                fact.validate_cast(self._cast)

        return send_structured(
            self._client,
            {
                "schema": _Passage,
                "messages": [
                    SystemMessage(_RULES),
                    UserMessage(json.dumps(context, ensure_ascii=False)),
                ],
            },
            validate=validate,
        )

    def _publish(
        self,
        event: DialogueFactEvent,
        previous: DialogueFactEvent | None = None,
    ) -> tuple[Situation, DialogueFactEvent]:
        """Publish the authored opening or commit a fully reconciled continuation."""

        # 1. Verify & prepare state
        if not event.location or not event.location.strip():
            raise ValueError("A running scene needs a location")
        state = self._initial_state if self._stage is None else self._stage.state

        # 2. Update states via reconcile
        draft = Situation(event.start(), event.location, list(self._players.values()), state)
        if previous is not None:
            reconcile(self._client, self._story.world, previous, event, draft)
            event.location = draft.location
            self._story.append(event)

        self._stage = draft
        return draft, event


    # --- Impl GameMaster --- #

    def initialize(self, **kwargs: object) -> tuple[Situation, DialogueFactEvent]:

        # 1. Verify redundant args
        if kwargs or self._stage is not None:
            raise RuntimeError("Initialize once with no arguments")

        # 2. Verify opening existed
        opening = self._story.opening
        if (
            (not isinstance(opening, DialogueFactEvent))
            or opening is not self._story.latest
        ):
            raise ValueError("Expected the original opening only")

        logger.debug("[Opening | %s | %s] %s", opening.start(), opening.location, opening.description)
        _trace_facts("Opening", opening)

        # 3. Publish opening, to start the gmc loop
        return self._publish(opening)

    def narrow(
        self, *, participant: Participant, situation: Situation, event: Event
    ) -> str:
        self._check(situation, event)

        if not isinstance(event, DialogueFactEvent):
            raise TypeError("Expected a dialogue fact event")

        actor = self._cast[self._tag(participant)]
        return "\n".join(m.format() for m in event.messages_for(actor))


    def resolve(
        self, *,
        situation: Situation,
        event: Event,
        desires: list[tuple[Participant, str]],
    ) -> tuple[Situation, DialogueFactEvent]:

        # 1. Check whether current event and received intensions
        self._check(situation, event)
        if not isinstance(event, DialogueFactEvent):
            raise TypeError("Expected a dialogue fact event")
        intentions = {self._tag(p): text for p, text in desires}
        if len(desires) != len(intentions) or intentions.keys() != self._players.keys():
            raise ValueError("Expected one intention per speaker")

        # 2. Pushes story
        turn = len(self._story)
        logger.debug("[Round %d | GM] Resolving intentions %s", turn,
                     json.dumps(intentions, ensure_ascii=False))
        passage = self._request(situation, intentions)

        # 3. Resolve facts and next event
        facts = [item.materialize(self._cast) for item in passage.facts]
        next_event = DialogueFactEvent.continuation(
            previous=situation.time,
            actors=list(self._cast.values()),
            facts=time_facts(self._client, facts),
            location=passage.location
        )

        # 4. Reconcile the draft before publishing it to the loop
        stage, next_event = self._publish(next_event, previous=event)
        logger.debug("[Round %d | Resolution | %s | %s | +%ds] %s",
                     turn, next_event.start(), stage.location,
                     next_event.elapse().total_seconds(), next_event.description)
        _trace_facts(f"Round {turn}", next_event)

        return stage, next_event
