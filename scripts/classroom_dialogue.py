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

from app.dialogue import DialogueActor, DialogueEvent, DialogueStory, DialogueWorld
from app.dialogue.narrator.gmc import DeepSeekGameMaster
from core.narrator.gmc import GMCLoop


def classroom() -> DialogueStory:
    alice = DialogueActor("alice", "Alice", "She likes Bob but hasn't told him.")
    bob = DialogueActor("bob", "Bob", "He needs to catch the last bus home.")
    world = DialogueWorld("After School", "A high school on the coast.", [alice, bob])
    story = DialogueStory(world)
    story.append(DialogueEvent(
        start=datetime(2026, 6, 1, 16, 30),
        description=(
            "Rain drums on the classroom windows. Only Alice and Bob are left. "
            "Bob turns his empty schoolbag upside down. A pencil rolls across "
            "the floor and stops against the tip of Alice's umbrella."
        ),
        actors=[alice, bob],
    ))
    return story


def run(client: DeepSeek, rounds: int) -> None:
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
    opening = next(iter(story))
    print(f"{story.world.name} | {opening.start():%H:%M:%S}\n{opening.description}", flush=True)
    loop.initialize()
    for turn in range(1, rounds + 1):
        loop.step()
        event = list(story)[-1]
        print(f"\nRound {turn} | {event.start():%H:%M:%S}\n{event.description}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a classroom dialogue with DeepSeek.")
    parser.add_argument("--rounds", type=int, default=2, help="Generated passages (default 2)")
    parser.add_argument("--trace", action="store_true",
                        help="Show private character views, intentions and GM decisions on stderr")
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
    try:
        run(DeepSeek(api_key=key), args.rounds)
    except APIError as exc:
        raise SystemExit(f"DeepSeek request failed ({type(exc).__name__}).") from None


if __name__ == "__main__":
    main()
