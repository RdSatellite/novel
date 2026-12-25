# binding.py (stage.binding) declares the fact types supported by a class.

from typing import Protocol, runtime_checkable

from .fact.base import Fact


@runtime_checkable
class FactBinding[F: Fact](Protocol):
    """
    This class support particular Fact types.
    
    NOTE: This is only a declaration, impls should promise take full use of.
    """

    @classmethod
    def fact_types(cls) -> tuple[type[F], ...]:
        ...
