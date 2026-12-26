# fox_stork_pairs.py compares two suppers while changing one personality at a time.

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.fox_stork import run_pairs


# Each pair in a comparison shares one participant's briefing.
COMPARISONS = {
    "pride": [("proud", "original"), ("proud", "proud")],
    "honesty": [("anxious", "original"), ("anxious", "frank")],
    "games": [("proud", "inventive"), ("playful", "inventive")],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run two stories per comparison, sequentially.")
    parser.add_argument("comparison", choices=[*COMPARISONS, "all"], nargs="?")
    parser.add_argument("--rounds", type=int, default=12, help="Round limit per story.")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Provide a positive round limit")
    if args.comparison is None:
        parser.print_help()
        for name, pairs in COMPARISONS.items():
            print(name, " | ", " vs ".join(f"Fox={fox}, Stork={stork}" for fox, stork in pairs))
        return
    if args.comparison == "all":
        pairs = [pair for group in COMPARISONS.values() for pair in group]
    else:
        pairs = COMPARISONS[args.comparison]
    run_pairs(pairs, args.rounds)


if __name__ == "__main__":
    main()
