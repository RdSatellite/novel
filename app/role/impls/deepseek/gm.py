# gm.py (role.impls.deepseek.gm) defines the DeepSeek impl of GameMaster with sgllm.  

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from pydantic import BaseModel, Field
from sgllm.llm.provider.deepseek import DeepSeek
from sgllm.message import SystemMessage, UserMessage

from ....event import WorldEvent
from ....situation import Situation
from ....world import World
from ....world.character import HasCharacters
from ...gm import GameMaster
from ...participant import Participant


class _Opening(BaseModel):
    location: str = Field(min_length=1)
    views: dict[str, str]


class _Scene(_Opening):
    description: str = Field(min_length=1)
    elapsed_seconds: int = Field(strict=True, ge=0)


@dataclass(frozen=True)
class _Participant:
    name: str
    description: str
    participant: Participant


_SYSTEM_PROMPT = """
You are the game master of a visual novel. Write in the opening's language.
Keep the cast together. Give the location and a view for every exact cast name.
Each view contains only what that character can observe. Keep private motives,
hidden actions and background secrets out of other characters' views.
Use an empty string when nothing is observable.
For the opening, identify the location and visible facts without advancing time.
For later rounds, resolve all desires together as intentions, not instructions
or guaranteed outcomes. Describe one objective scene, retaining relevant
ongoing facts. Stop at the next meaningful decision. Report elapsed seconds,
which may be zero. Do not treat the opening as a recurring event.
"""


class DeepSeekGameMaster(GameMaster):
    
    def __init__(
        self,
        client: DeepSeek,
        world: World,
        participant_for: Callable[[str], Participant],
    ) -> None:
        """
        Args:
            client: the client. sgllm.llm.DeepSeek
            world: the World story happens in
            participant_for: build_fn of Participant
        """
        self._client = client
        
        # Resolve World
        if not isinstance(world, HasCharacters):
            raise TypeError("DeepSeekGameMaster requires a world with characters")
        characters = world.characters
        names = [c.name for c in characters]
        if any(not name.strip() for name in names) or len(set(names)) != len(names):
            raise ValueError("Character names must be nonempty and unique")
        self._world = world

        # Resolve GMC settings
        self._cast = [
            _Participant(c.name, c.description, participant_for(c.name))
            for c in characters
        ]
        if len({id(p.participant) for p in self._cast}) != len(self._cast):
            raise ValueError("Each character needs a distinct participant")
        self._current: tuple[Situation, WorldEvent] | None = None       # What is happening
        self._views: dict[str, str] = {}                                # Participants's view

    def _name(self, participant: Participant) -> str:
        """Name of a participant"""

        for actor in self._cast:
            if actor.participant is participant:
                return actor.name

        raise ValueError("Unknown participant")

    def _check_current(self, situation: Situation, event: WorldEvent) -> None:
        """Check whether the event is happening"""

        if (self._current is None or self._current[0] is not situation
                or self._current[1] is not event):
            raise ValueError("Expected the current situation and event")

    def _request[T: _Opening](
        self, 
        schema: type[T], 
        **state: object
    ) -> T:
        """Build request"""

        cast = {p.name: p.description for p in self._cast}
        context = {
            "world": self._world.name,
            "background": self._world.description,
            "opening": self._world.opening,
            "cast": cast,
            **state,
        }
        result: T = self._client.send_structured({
            "schema": schema,
            "messages": [
                SystemMessage(_SYSTEM_PROMPT),
                UserMessage(json.dumps(context, ensure_ascii=False)),
            ],
        })
        if result.views.keys() != cast.keys():
            raise ValueError("Expected exactly one view per character")
        return result

    def _publish(
        self, event: WorldEvent, scene: _Opening
    ) -> tuple[Situation, WorldEvent]:
        """Publish a WorldEvent"""
        actors = [p.participant for p in self._cast]
        situation = Situation(event.time, scene.location, actors)
        self._current = (situation, event)
        self._views = scene.views
        return self._current

    # --- Impl GameMaster --- #

    def initialize(self, **kwargs: Any) -> tuple[Situation, WorldEvent]:
        if kwargs:
            raise TypeError("Opening conditions come from the world")
        start = self._world.start
        opening = self._request(_Opening, phase="opening", time=start.time.isoformat())
        return self._publish(WorldEvent(start, self._world.opening), opening)

    def narrow(
        self, *, participant: Participant, situation: Situation, event: WorldEvent
    ) -> str:
        self._check_current(situation, event)

        return self._views[self._name(participant)]

    def resolve(
        self, *,
        situation: Situation,
        event: WorldEvent,
        desires: list[tuple[Participant, str]],
    ) -> tuple[Situation, WorldEvent]:
        self._check_current(situation, event)

        intentions = {self._name(p): text for p, text in desires}
        if len(intentions) != len(desires) or len(intentions) != len(self._cast):
            raise ValueError("Expected one desire per character")

        scene = self._request(
            _Scene,
            phase="continuation",
            time=event.time.time.isoformat(),
            location=situation.location,
            previous=event.description,
            desires=intentions,
        )
        when = event.time.time + timedelta(seconds=scene.elapsed_seconds)
        return self._publish(WorldEvent(event.time.advance(when), scene.description), scene)
    