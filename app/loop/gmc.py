# gmc.py defines the GM controlled story loop

from functools import partial

from ..role import GameMaster, Participant
from ..event import WorldEvent
from ..situation import Situation


class GMCLoop:

    def __init__(self, gm: GameMaster) -> None:
        self._gm = gm

        self._situation: Situation | None = None
        self._event: WorldEvent | None = None
        self._views: dict[int, str] = {}

    def _view(self, p: Participant) -> WorldEvent:
        assert self._situation is not None and self._event is not None
        key = id(p)
        if key not in self._views:
            reveal = partial(
                self._gm.narrow,
                participant=p,
                situation=self._situation,
                event=self._event
            )
            self._views[key] = p._narrow(self._event.time, reveal).description

        return WorldEvent(self._event.time, self._views[key])

    def initialize(self, **kwargs: object) -> None:
        self._situation, self._event = self._gm.initialize(**kwargs)
        self._views.clear()

    def step(self) -> None:
        if self._situation is None or self._event is None:
            raise RuntimeError("Call initialize() before step()")
        participants = tuple(self._situation.participants)

        # 1. Perceive
        for p in participants:
            p.perceive(event=self._view(p))

        # 2. Desire & Resolve
        desires = [(p, p.desire()) for p in participants]
        self._situation, self._event = self._gm.resolve(
            situation=self._situation,
            event=self._event,
            desires=desires
        )
        self._views.clear()

        # 3. Experience
        for p in participants:
            p.experience(event=self._view(p))
