# describe.py (stage.feature) defines descriptions and their subject.

from typing import Protocol, runtime_checkable

from .tag import Tag


@runtime_checkable
class Describe(Protocol):
    """The entity has an objective description."""

    @property
    def description(self) -> str:
        """Objective description of this entity."""
        ...


@runtime_checkable
class Described(Describe, Tag, Protocol):
    """
    An identifiable subject with a partial account of what is known about it.

    The tag identifies the subject even as its description changes.

    Omitted details remain unspecified. Silence does not establish absence.
    """

