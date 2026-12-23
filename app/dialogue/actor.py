# actor.py (dialogue.actor) defines a character in a dialogue story.

from core.stage import Actor


class DialogueActor(Actor):
    
    def __init__(
        self, 
        tag: str,
        name: str,
        description: str
    ) -> None:
        
        self._tag = tag
        self._name = name
        self._description = description

    @property
    def name(self) -> str:
        """Name of this actor. (GM/Observer's view)"""
        return self._name

    # --- Impl Describe (Actor) --- #

    @property
    def description(self) -> str:
        return self._description

    # --- Impl Tag (Actor) --- #

    @property
    def tag(self) -> str:
        return self._tag
