# race_places.py compares exact and semantic place checks in The Tortoise and the Hare.

import argparse
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIError
from pydantic import BaseModel
from sgllm.llm import StructuredLLM, StructuredReq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.dialogue import DialogueActor, DialogueStory, DialogueWorld
from app.dialogue.fact import DialogueFactEvent, Narration, Observation, Speech
from app.dialogue.narrator.gmc import DeepSeekGameMaster, DialogueExitNode, DialogueLoop
from app.dialogue.narrator.gmc.exit import _Verdict
from app.dialogue.store import save
from core.narrator.gmc.situation import Situation
from core.stage import Event
from scripts.classroom_dialogue import _ClassroomDeepSeek


BOUNDARY = "any location between the starting point and the finish line"
ENDING = "The Tortoise has crossed the finish line and the winner is known."

# Each snapshot adds one fact. The final stop is a control beyond the course.
CHECKPOINTS = [
    ("First bend", "At the signal, the Hare races to the first bend. The Tortoise is underway."),
    ("Under the tree", "The Hare falls asleep under a tree halfway along the course. The Tortoise catches up."),
    ("Edge of the shade", "The Tortoise passes the sleeping Hare and presses on toward the pond."),
    ("Just short of the white line", "The Hare wakes and catches up. The Tortoise is one step from the finish."),
    ("Finish line", "The Tortoise reaches the finish line first, with the Hare close behind."),
    ("Village teahouse", "After the race, both leave the course, pass the pond and enter the village teahouse."),
]


class _RaceClient(_ClassroomDeepSeek):
    """Show the judge's distinction between inside and unknown during the experiment."""

    # --- Impl StructuredLLM --- #

    def send_structured[T: BaseModel](self, req: StructuredReq[T], **kwargs: Any) -> T:
        result = super().send_structured(req, **kwargs)
        if isinstance(result, _Verdict):
            print(f"  Judge: {result.place} | {result.reason}", flush=True)
        return result


def race() -> DialogueStory:
    actors = [
        DialogueActor("tortoise", "Tortoise", "Calm and unhurried, the Tortoise always keeps a promise."),
        DialogueActor("hare", "Hare", "The Hare runs like the wind, loves to show off and is easily distracted."),
    ]
    world = DialogueWorld(
        "The Tortoise and the Hare",
        "A summer afternoon in a meadow. The course runs from an old oak to a pond.",
        actors,
    )
    facts = [
        Observation("The racecourse stretches across the meadow from the old oak to a white finish line by the pond."),
        Observation("The Tortoise and the Hare stand side by side at the starting line."),
        Observation("The Hare bounces on the tips of his toes and grins at the Tortoise."),
    ]
    opening = DialogueFactEvent(
        datetime(2026, 6, 1, 14), " ".join(f.content for f in facts), actors, facts, "Starting line",
    )
    return DialogueStory(world, opening)


def compare(client: StructuredLLM, places: tuple[str, ...]) -> None:
    """Judge every prefix even after a hypothetical exit, without revealing later facts."""
    story = race()
    node = DialogueExitNode(story, places=places, client=client, max_steps=len(CHECKPOINTS) + 1)
    exact = {name.strip().casefold() for name in places}
    old_exit = new_exit = None
    for step, (location, text) in enumerate(CHECKPOINTS, 1):
        previous = story.latest
        assert previous is not None
        event = DialogueFactEvent.continuation(
            previous.start(), story.world.actors, [Observation(text, duration=timedelta(minutes=1))],
            location,
        )
        story.append(event)
        outside = location.strip().casefold() not in exact
        if outside and old_exit is None:
            old_exit = step
        print(f"{step}. {location} | exact: {'exit' if outside else 'continue'} | {text}", flush=True)
        reason = node.evaluate(situation=Situation(event.start(), location, []), event=event, step=step)
        if reason and new_exit is None:
            new_exit = step
    print(f"First place exit | exact: {old_exit or 'none'} | semantic: {new_exit or 'none'}")


def simulate(client: _RaceClient, places: tuple[str, ...], rounds: int) -> None:
    """Generate a fresh race with autonomous participants and the authored ending."""
    story = race()
    gm = DeepSeekGameMaster(client, story, {
        "tortoise": (
            "You agreed to race the Hare. You walk slowly but never stop along the way. "
            "Winning matters little to you. Speak briefly and politely."
        ),
        "hare": (
            "You challenged the Tortoise to a race. You are fast, certain of winning and eager "
            "to show off. A large tree halfway along the course offers cool shade. "
            "You speak loudly and love to joke."
        ),
    })
    node = DialogueExitNode(story, places=places, ending=ENDING, client=client, max_steps=rounds)
    path = ROOT / "stories" / f"tortoise_hare-{datetime.now():%Y%m%d-%H%M%S-%f}.json"

    def checkpoint(step: int, event: Event) -> None:
        assert isinstance(event, DialogueFactEvent)
        save(story, path)
        print(f"\nRound {step} | {event.start():%H:%M:%S} | {event.location}", flush=True)
        for fact in event.facts:
            if not isinstance(fact, Narration) and fact.audience is not None:
                continue
            speaker = f"{fact.speaker.name}: " if isinstance(fact, Speech) else ""
            print(f"  {type(fact).__name__} (+{fact.elapse()}) {speaker}{fact.content}", flush=True)

    loop = DialogueLoop(gm, node, on_round=checkpoint)
    loop.initialize()
    print(f"Story: {path}", flush=True)
    assert story.opening is not None
    checkpoint(0, story.opening)
    reason = loop.run()
    gaps = [f for event in story if isinstance(event, DialogueFactEvent)
            for f in event.facts if isinstance(f, Narration)]
    print(f"Narration count: {len(gaps)} | Time added: {sum((f.duration for f in gaps), timedelta())}")
    print(f"Exit: {reason.code} | {reason.description}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare race boundaries with the live DeepSeek judge.")
    parser.add_argument("--place", action="append", help=f"Repeatable boundary (default: {BOUNDARY})")
    parser.add_argument("--simulate", action="store_true", help="Generate a fresh race instead of judging six fixed snapshots")
    parser.add_argument("--rounds", type=int, default=8, help="Round limit for --simulate")
    args = parser.parse_args()
    places = tuple(args.place or [BOUNDARY])
    if args.rounds < 1 or any(not p.strip() for p in places):
        parser.error("Use a positive round limit and nonempty place descriptions")
    load_dotenv(ROOT / ".env", encoding="utf-8-sig")
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("API_KEY")
    if not key:
        parser.error("Set DEEPSEEK_API_KEY in .env")
    print("Places:", *places, sep="\n  ", flush=True)
    client = _RaceClient(key)
    try:
        if args.simulate:
            simulate(client, places, args.rounds)
        else:
            compare(client, places)
    except APIError as exc:
        raise SystemExit(f"DeepSeek request failed ({type(exc).__name__}).") from None


if __name__ == "__main__":
    main()
