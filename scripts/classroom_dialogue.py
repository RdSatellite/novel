# classroom_dialogue.py runs Alice and Bob's classroom scene with DeepSeek.

import argparse
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIError
from sgllm.llm import BaseReq, ToolCallDecision, ToolCallReq
from sgllm.llm.provider.deepseek import DeepSeek, ReasoningEffort, ThinkingType
from sgllm.llm.tool.provider.openai import OpenAIFunction, OpenAIToolCall

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.dialogue import DialogueActor, DialogueStory, DialogueWorld
from app.dialogue.fact import DialogueFactEvent, Observation
from app.dialogue.narrator.gmc import DeepSeekGameMaster, DialogueExitNode, DialogueLoop
from app.dialogue.narrator.gmc.state import ActorState, PlaceState, ThingState
from app.dialogue.store import save
from core.narrator.gmc import ExitReason
from core.stage import Event


PLACES = ("Classroom", "Corridor", "School gate")
logger = logging.getLogger("app.dialogue.classroom")


class _ClassroomDeepSeek(DeepSeek):
    """Use low thinking throughout the classroom, including multi-step tool calls."""

    def __init__(self, api_key: str) -> None:
        super().__init__(api_key)
        self.settings.thinking_type = ThinkingType.ENABLED
        self.settings.reasoning_effort = ReasoningEffort.LOW
        self._tool_context: dict[tuple[str, ...], str] = {}

    # --- Impl ToolCallLLM --- #

    def decide_callings(
        self, req: ToolCallReq[OpenAIFunction], **kwargs: Any,
    ) -> ToolCallDecision[OpenAIToolCall]:
        # sgllm's generic tool history omits DeepSeek's required continuation field.
        # Keep it only for the active review and never attach it to logged messages.
        messages = [m.to_dict() for m in req["messages"]]
        prior = {}
        for message in messages:
            if calls := message.get("tool_calls"):
                ids = tuple(call["id"] for call in calls)
                if ids in self._tool_context:
                    prior[ids] = message["reasoning_content"] = self._tool_context[ids]
        self._tool_context.clear()
        params = self._get_params({**kwargs, "stream": False})
        response = self.client.chat.completions.create(
            **params, messages=messages, tools=[tool.to_dict() for tool in req["tools"]],
        )
        choice = response.choices[0]
        reply = choice.message
        actions = []
        for call in reply.tool_calls or []:
            if call.type != "function":
                raise ValueError(f"Unsupported tool call type {call.type!r}")
            actions.append(OpenAIToolCall(
                id=call.id, name=call.function.name, arguments=call.function.arguments,
            ))
        if actions:
            prior[tuple(call.id for call in actions)] = getattr(reply, "reasoning_content", "") or ""
            self._tool_context = prior
        return ToolCallDecision(reply.content or "", choice.finish_reason, actions)


class _TracingDeepSeek(_ClassroomDeepSeek):
    """Capture model text before MyLLMTools parses a structured reply."""

    # --- Impl BaseLLM --- #

    def send(self, req: BaseReq, **kwargs: Any) -> str:
        raw = super().send(req, **kwargs)
        logger.debug("[DeepSeek | Raw reply] %r", raw)
        return raw


@contextmanager
def trace_run(path: Path) -> Iterator[None]:
    """Keep a private trace separate from the story and provider HTTP logs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = logging.getLogger("app.dialogue")
    level, propagate = trace.level, trace.propagate
    recording = logging.FileHandler(path, mode="x", encoding="utf-8")
    recording.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
    trace.setLevel(logging.DEBUG)
    trace.propagate = False
    trace.addHandler(recording)
    try:
        print(f"Trace file: {path}", file=sys.stderr, flush=True)
        yield
    except Exception as exc:
        logger.error("[Run failed] %s", type(exc).__name__)
        raise
    finally:
        trace.removeHandler(recording)
        recording.close()
        trace.setLevel(level)
        trace.propagate = propagate


def classroom() -> DialogueStory:
    alice = DialogueActor("alice", "Alice", "She likes Bob but hasn't told him.")
    bob = DialogueActor("bob", "Bob", "He needs to catch the last bus home.")
    world = DialogueWorld("After School", "A high school on the coast.", [alice, bob])
    facts = [
        Observation("Rain drums on the classroom windows. Only Alice and Bob are left."),
        Observation("Bob turns his empty schoolbag upside down."),
        Observation("A pencil rolls across the floor and stops against the tip of Alice's umbrella."),
    ]
    opening = DialogueFactEvent(
        start=datetime(2026, 6, 1, 16, 30),
        description=" ".join(fact.content for fact in facts),
        actors=[alice, bob],
        facts=facts,
        location="Classroom",
    )
    return DialogueStory(world, opening=opening)


def run(
    client: DeepSeek, rounds: int, output: Path, *,
    places: tuple[str, ...] = PLACES, ending: str | None = None,
) -> ExitReason:
    story = classroom()
    gm = DeepSeekGameMaster(client, story, {
        "alice": (
            "You have the only umbrella. You like Bob and wish you had more time "
            "together. You often hide your nerves behind a dry joke."
        ),
        "bob": (
            "You forgot your umbrella. The last bus leaves at 16:35 and the stop "
            "is a three-minute walk away. You like Alice's company. You speak plainly."
        ),
    }, initial_state={
        ActorState.name(): {"bob": "Forgot his umbrella."},
        PlaceState.name(): {"Classroom": "Rain drums on the windows."},
        ThingState.name(): {"umbrella": "Belongs to Alice."},
    })

    def checkpoint(turn: int, event: Event) -> None:
        if not isinstance(event, DialogueFactEvent):
            raise TypeError("Expected a classroom fact event")
        save(story, output)
        print(f"\nRound {turn} | {event.start():%H:%M:%S} | {event.location}\n"
              f"{event.description}", flush=True)

    node = DialogueExitNode(story, max_steps=rounds, places=places, ending=ending, client=client)
    loop = DialogueLoop(gm, node, on_round=checkpoint)
    opening = story.opening
    assert opening is not None
    print(f"{story.world.name} | {opening.start():%H:%M:%S}\n{opening.description}", flush=True)
    loop.initialize()
    save(story, output)
    print(f"Story file: {output}", file=sys.stderr, flush=True)
    reason = loop.run()
    print(f"\nExit | {reason.code} | {loop.steps} completed", flush=True)
    logger.debug("[Exit | %s] %s", reason.code, reason.description)
    return reason


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a classroom dialogue with DeepSeek.")
    parser.add_argument("--rounds", type=int, default=2, help="Maximum generated rounds (default 2)")
    parser.add_argument("--place", action="append", metavar="DESCRIPTION", help=(
        "Describe a story boundary, e.g. \"Alice's school\". Repeat for multiple places. "
        "The judge stops the scene only when it is clearly outside all supplied places. "
        "Supplying any replaces the defaults (Classroom, Corridor, School gate)."
    ))
    parser.add_argument("--ending", help="Optional author condition judged after each eligible round")
    parser.add_argument("--output", type=Path, help="JSON destination (default: a new file in stories/)")
    parser.add_argument("--trace", action="store_true",
                        help="Save private prompts, raw replies and retries to a .trace.log "
                             "beside the story")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.place and any(not name.strip() for name in args.place):
        parser.error("--place cannot be blank")
    if args.ending is not None and not args.ending.strip():
        parser.error("--ending cannot be blank")
    load_dotenv(ROOT / ".env", encoding="utf-8-sig")
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("API_KEY")
    if not key:
        parser.error("Set DEEPSEEK_API_KEY in the project .env file")
    output = args.output or ROOT / "stories" / f"classroom-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    if output.suffix.lower() != ".json" or output.exists():
        parser.error("Choose a new .json file to avoid overwriting a previous run")
    trace_path = output.with_suffix(".trace.log")
    if args.trace and trace_path.exists():
        parser.error("Choose a new output name to avoid overwriting a previous trace")
    provider = _TracingDeepSeek if args.trace else _ClassroomDeepSeek
    try:
        with trace_run(trace_path) if args.trace else nullcontext():
            client = provider(api_key=key)
            logger.debug("[DeepSeek] model=%s thinking=%s effort=%s", client.settings.model,
                         client.settings.thinking_type, client.settings.reasoning_effort)
            run(client, args.rounds, output,
                places=tuple(args.place or PLACES), ending=args.ending)
    except APIError as exc:
        raise SystemExit(f"DeepSeek request failed ({type(exc).__name__}).") from None


if __name__ == "__main__":
    main()
