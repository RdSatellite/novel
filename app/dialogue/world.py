# world.py (dialogue.world) defines the setting and cast shared by dialogue stories.

from core.stage import World
from core.stage.entity import HasActors
from core.stage.feature import Describe

from .actor import DialogueActor


class DialogueWorld(World, HasActors[DialogueActor], Describe):

    def __init__(
        self,
        name: str,
        description: str,
        actors: list[DialogueActor]
    ) -> None:

        if len({actor.tag for actor in actors}) != len(actors):
            raise ValueError("Actor tags must be unique within a world")

        self._name = name
        self._description = description
        self._actors = actors.copy()

    # --- Impl World --- #

    @property
    def name(self) -> str:
        return self._name

    # --- Impl HasActors --- #

    @classmethod
    def actor_type(cls) -> type[DialogueActor]:
        return DialogueActor

    @property
    def actors(self) -> list[DialogueActor]:
        return self._actors.copy()

    # --- Impl Describe --- #

    @property
    def description(self) -> str:
        return self._description
