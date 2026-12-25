# base.py (render.base) defines the story renderer protocol.

from typing import Any, Protocol, runtime_checkable

from core.stage import Story


@runtime_checkable
class Renderer[S: Story, R: Any](Protocol):
    """Render a story of the declared type into prose."""

    @classmethod
    def story_type(cls) -> type[S]:
        """Return the story class supported by this renderer."""
        ...

    def render(self, story: S) -> R:
        """Return prose for the supplied story."""
        ...
