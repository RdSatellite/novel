# classroom_dialogue.py runs Alice and Bob's classroom scene with DeepSeek.

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError
from sgllm.llm.provider.deepseek import DeepSeek

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.dialogue import DialogueActor, DialogueStory, DialogueWorld
from app.dialogue.fact import DialogueFactEvent, Observation
from app.dialogue.narrator.gmc import DeepSeekGameMaster
from app.dialogue.store import save
from core.narrator.gmc import GMCLoop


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


def run(client: DeepSeek, rounds: int, output: Path) -> None:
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
    })
    loop = GMCLoop(gm)
    opening = story.opening
    assert opening is not None
    print(f"{story.world.name} | {opening.start():%H:%M:%S}\n{opening.description}", flush=True)
    loop.initialize()
    save(story, output)
    print(f"Story file: {output}", file=sys.stderr, flush=True)
    for turn in range(1, rounds + 1):
        loop.step()
        save(story, output)
        event = story.latest
        assert event is not None
        print(f"\nRound {turn} | {event.start():%H:%M:%S}\n{event.description}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a classroom dialogue with DeepSeek.")
    parser.add_argument("--rounds", type=int, default=2, help="Generated passages (default 2)")
    parser.add_argument("--output", type=Path, help="JSON destination (default: a new file in stories/)")
    parser.add_argument("--trace", action="store_true",
                        help="Show facts, audiences, private views and intentions on stderr")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.trace:
        trace = logging.getLogger("app.dialogue.narrator.gmc")
        trace.setLevel(logging.DEBUG)
        trace.addHandler(logging.StreamHandler())
        trace.propagate = False

    load_dotenv(ROOT / ".env", encoding="utf-8-sig")
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("API_KEY")
    if not key:
        parser.error("Set DEEPSEEK_API_KEY in the project .env file")
    output = args.output or ROOT / "stories" / f"classroom-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    if output.suffix.lower() != ".json" or output.exists():
        parser.error("Choose a new .json file to avoid overwriting a previous run")
    try:
        run(DeepSeek(api_key=key), args.rounds, output)
    except APIError as exc:
        raise SystemExit(f"DeepSeek request failed ({type(exc).__name__}).") from None


if __name__ == "__main__":
    main()
