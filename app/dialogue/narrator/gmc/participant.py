# participant.py (dialogue.deepseek) gives one speaker a private perspective.

import json
import logging

from sgllm.llm.provider.deepseek import DeepSeek
from sgllm.message import SystemMessage, UserMessage

from core.narrator.gmc.event import GMCEvent
from core.narrator.gmc.role import Participant
from core.stage import Event

logger = logging.getLogger(__name__)


class DeepSeekParticipant(Participant):

    def __init__(self, client: DeepSeek, name: str, briefing: str) -> None:
        self._client = client
        self._name = name
        self._briefing = briefing
        self._current: str | None = None
        self._intention: str | None = None
        self._history: list[dict[str, str]] = []

    @staticmethod
    def _read(event: Event) -> str:
        if not isinstance(event, GMCEvent):
            raise TypeError("Expected a narrowed GMC event.")
        return f"{event.description()}\nScene time after these events: {event.start().isoformat()}"

    # --- Impl Participant --- #

    def perceive(self, *, event: Event) -> None:
        self._current = self._read(event)
        logger.debug("[Round %d | Perception | %s] %s",
                     len(self._history) + 1, self._name, self._current or "<empty>")

    def desire(self) -> str:
        if self._current is None:
            raise RuntimeError("Perceive the scene before forming an intention")

        if self._intention is None:
            context = {
                "name": self._name,
                "what_you_know": self._briefing,
                "recent_turns": self._history,
                "now": self._current,
            }

            text = self._client.send({"messages": [
                SystemMessage(
                    "You are the named speaker. Use the language of the scene. "
                    "Use scene time to track chronology even if you cannot see a clock. "
                    "Give one brief first-person intention, including any exact "
                    "words you want to say. You may stay silent. Leave other "
                    "people's actions and the outcome undecided."
                ),
                UserMessage(json.dumps(context, ensure_ascii=False)),
            ]}).strip()

            if not text:
                raise ValueError("Expected an intention")
            self._intention = text
            logger.debug("[Round %d | Desire | %s] %s",
                         len(self._history) + 1, self._name, text)
        else:
            logger.debug("[Round %d | Cached desire | %s] %s",
                         len(self._history) + 1, self._name, self._intention)

        return self._intention

    def experience(self, *, event: Event) -> None:
        if self._current is None or self._intention is None:
            raise RuntimeError("No pending intention")
        
        self._history.append({
            "before": self._current,
            "intended": self._intention,
            "observed": self._read(event),
        })
        logger.debug("[Round %d | Experience | %s] %s",
                     len(self._history), self._name, self._history[-1]["observed"] or "<empty>")
        self._current = None
        self._intention = None
