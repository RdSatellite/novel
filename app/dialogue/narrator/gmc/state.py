# state.py (dialogue.narrator.gmc) names the categories tracked in dialogue scenes.

from core.narrator.gmc.situation import StateItem


class ActorState(StateItem):
    @classmethod
    def name(cls) -> str:
        return "actor"


class PlaceState(StateItem):
    @classmethod
    def name(cls) -> str:
        return "place"


class ThingState(StateItem):
    @classmethod
    def name(cls) -> str:
        return "thing"
