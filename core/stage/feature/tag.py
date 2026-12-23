# tagged.py defines the tag feature

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Tag(Protocol):
    """The entity can be uniquely identified by a tag."""

    @property
    def tag(self) -> Any:
        """
        The unique tag of this entity.

        The implementation should promise that this tag is unique.
        """
        ...
