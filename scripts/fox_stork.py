# fox_stork.py simulates two supper invitations on consecutive evenings.

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.dialogue import DialogueActor, DialogueStory, DialogueWorld
from app.dialogue.fact import DialogueFactEvent, Narration, Observation, Speech
from app.dialogue.narrator.gmc import DeepSeekGameMaster, DialogueExitNode, DialogueLoop
from app.dialogue.store import save
from core.stage import Event
from scripts.classroom_dialogue import _ClassroomDeepSeek


FOXES = {
    "original": "You enjoy a clever joke but value your reputation as a generous host.",
    "proud": (
        "You pride yourself on always getting the better of a guest. A complaint "
        "sounds like a challenge to your wit. You hate being laughed at yourself."
    ),
    "anxious": (
        "You make jokes when you fear people find you dull. You watch every "
        "expression for signs of disapproval and find silence unbearable."
    ),
    "playful": (
        "You grew up trading practical jokes with your siblings. To you a good "
        "joke is an invitation to play, and being outwitted is half the fun."
    ),
}
STORKS = {
    "original": "You value courtesy and believe in returning hospitality in kind.",
    "proud": (
        "You would sooner go hungry than beg a host for special treatment. "
        "You remember a slight long after an apology and prefer deeds to arguments."
    ),
    "frank": (
        "You speak plainly as soon as something bothers you. You care more about "
        "an honest answer than good manners and enjoy a joke once everyone is in on it."
    ),
    "inventive": (
        "You delight in solving awkward practical problems with whatever is at hand. "
        "When someone sets you a puzzle, you wonder whether they could solve one too."
    ),
}


def briefings(fox: str, stork: str) -> dict[str, str]:
    """Vary only the private dispositions. Both invitations and the prank stay fixed."""
    return {
        "fox": (
            "You are hosting Stork tonight and are invited to her home tomorrow at six. "
            "You chose flat saucers because you think watching her eat soup will be funny. "
            f"{FOXES[fox]}"
        ),
        "stork": (
            "You are Fox's guest tonight. Tomorrow at six you host him at your cottage. "
            "You have fresh fish, two tall narrow-necked jars and ordinary bowls. "
            f"{STORKS[stork]} "
            "Decide how to serve supper in light of how Fox treats you."
        ),
    }


BRIEFINGS = briefings("original", "original")
ENDING = (
    "At Stork's supper on the second evening, Fox has responded to the way "
    "the food was served and Stork has had her say in reply, or the second "
    "invitation has been explicitly cancelled."
)


def supper() -> DialogueStory:
    actors = [
        DialogueActor("fox", "Fox", "Fox has a broad muzzle and laps soup with his tongue."),
        DialogueActor("stork", "Stork", "Stork has a long, narrow beak and a keen memory."),
    ]
    world = DialogueWorld(
        "The Fox and the Stork",
        "Two cottages face each other across a brook. The neighbours have agreed "
        "to dine together at six on two consecutive evenings, first at Fox's "
        "cottage on June 1, then at Stork's on June 2.",
        actors,
    )
    facts = [
        Observation("The clock strikes six. Stork and Fox sit down at Fox's kitchen table."),
        Observation("Before each guest is a thin layer of fragrant soup in a flat saucer."),
        Observation("On the mantel are two invitations, one for tonight at Fox's and one for tomorrow at six at Stork's."),
    ]
    opening = DialogueFactEvent(
        datetime(2026, 6, 1, 18), " ".join(f.content for f in facts), actors, facts, "Fox's kitchen",
    )
    return DialogueStory(world, opening)


def simulate(client: _ClassroomDeepSeek, rounds: int, fox: str = "original", stork: str = "original") -> None:
    story = supper()
    gm = DeepSeekGameMaster(client, story, briefings(fox, stork))
    node = DialogueExitNode(story, ending=ENDING, client=client, max_steps=rounds)
    pairing = "" if fox == stork == "original" else f"-{fox}-{stork}"
    path = ROOT / "stories" / f"fox_stork-{datetime.now():%Y%m%d-%H%M%S-%f}{pairing}.json"
    print(f"Fox = {fox} | Stork = {stork}", flush=True)

    def checkpoint(step: int, event: Event) -> None:
        assert isinstance(event, DialogueFactEvent)
        save(story, path)
        print(f"\nRound {step} | {event.start()} | {event.location}", flush=True)
        for fact in event.facts:
            if isinstance(fact, Narration):
                label = f"Narration (+{fact.elapse()})"
            elif fact.audience is not None:
                continue
            else:
                label = fact.speaker.name if isinstance(fact, Speech) else "Observation"
            print(f"  {label}: {fact.content}", flush=True)

    loop = DialogueLoop(gm, node, on_round=checkpoint)
    loop.initialize()
    print(f"Story: {path}", flush=True)
    assert story.opening is not None
    checkpoint(0, story.opening)
    reason = loop.run()
    print(f"Exit: {reason.code} | {reason.description}")


def run_pairs(pairs: list[tuple[str, str]], rounds: int) -> None:
    """Give each pairing a fresh client and story."""
    load_dotenv(ROOT / ".env", encoding="utf-8-sig")
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("API_KEY")
    if not key:
        raise SystemExit("Set DEEPSEEK_API_KEY or API_KEY in .env")
    try:
        for fox, stork in pairs:
            simulate(_ClassroomDeepSeek(key), rounds, fox, stork)
    except APIError as exc:
        raise SystemExit(f"DeepSeek request failed ({type(exc).__name__}).") from None


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate The Fox and the Stork across two evenings.")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--fox", choices=FOXES, default="original")
    parser.add_argument("--stork", choices=STORKS, default="original")
    parser.add_argument("--list", action="store_true", help="Show private personalities offline.")
    args = parser.parse_args()
    if args.list:
        for role, choices in (("Fox", FOXES), ("Stork", STORKS)):
            print(role)
            for name, description in choices.items():
                print(f"  {name} | {description}")
        return
    if args.rounds < 1:
        parser.error("Provide a positive round limit")
    run_pairs([(args.fox, args.stork)], args.rounds)


if __name__ == "__main__":
    main()
