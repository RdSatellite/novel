# loop.py (dialogue.narrator.gmc) runs dialogue rounds until an exit condition holds.

from typing import Callable

from core.narrator.gmc import ExitNode, ExitReason, GMCLoop
from core.narrator.gmc.role import GameMaster
from core.stage import Event


class DialogueLoop(GMCLoop):
    """Evaluate the exit node after every completed round, including manual steps."""

    def __init__(
        self,
        gm: GameMaster,
        exit_node: ExitNode,
        *,
        on_round: Callable[[int, Event], None] | None = None,
    ) -> None:
        super().__init__(gm)
        self._exit_node = exit_node
        self._on_round = on_round
        self._steps = 0
        self._reason: ExitReason | None = None
        self._pending = False
        self._checkpoint_due = False

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def reason(self) -> ExitReason | None:
        return self._reason

    def initialize(self, **kwargs: object) -> None:
        if self._situation is not None:
            raise RuntimeError("Dialogue already initialized")
        super().initialize(**kwargs)

    def _finish_round(self) -> None:
        assert self._situation is not None and self._event is not None

        if self._checkpoint_due and self._on_round is not None:
            self._on_round(self._steps, self._event)
            self._checkpoint_due = False

        self._reason = self._exit_node.evaluate(
            situation=self._situation,
            event=self._event,
            step=self._steps,
        )
        self._pending = False

    def step(self) -> None:
        if self._reason is not None:
            raise RuntimeError("Dialogue has ended")
        if self._pending:
            raise RuntimeError("Call run() to finish the pending round")

        super().step()
        self._steps += 1
        self._pending = True
        self._checkpoint_due = self._on_round is not None
        self._finish_round()

    def run(self) -> ExitReason:
        """Start or resume, finishing a pending round before generating more events."""
        if self._situation is None:
            self.initialize()

        if self._pending:
            self._finish_round()

        while self._reason is None:
            self.step()

        return self._reason
