# render_plodder.py retells a saved dialogue story with Plodder and DeepSeek.

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError
from sgllm.llm.provider.deepseek import DeepSeek, ReasoningEffort, ThinkingType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.dialogue.renderer import PlodderRenderer
from app.dialogue.store import load


def main() -> None:
    parser = argparse.ArgumentParser(description="Retell a saved dialogue story with Plodder.")
    parser.add_argument("story", nargs="?", type=Path, default=ROOT / "stories" / "rain.json",
                        help="Saved dialogue JSON (default: stories/rain.json)")
    parser.add_argument("-o", "--output", type=Path, help="Also save the prose to a new UTF-8 file")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        story = load(args.story)
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot load {args.story}: {exc}")

    load_dotenv(ROOT / ".env", encoding="utf-8-sig")
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("API_KEY")
    if not key:
        parser.error("Set DEEPSEEK_API_KEY in the project .env file")

    client = DeepSeek(api_key=key)
    client.settings.thinking_type = ThinkingType.ENABLED
    client.settings.reasoning_effort = ReasoningEffort.LOW
    try:
        prose = PlodderRenderer(client).render(story)
    except APIError as exc:
        raise SystemExit(f"DeepSeek request failed ({type(exc).__name__}).") from None
    except ValueError as exc:
        raise SystemExit(f"Invalid Plodder response: {exc}") from None

    if not prose:
        print("No public events to render.", file=sys.stderr)
        return
    print(prose)
    if args.output:
        try:
            with args.output.open("x", encoding="utf-8") as output:
                print(prose, file=output)
        except OSError as exc:
            raise SystemExit(f"Cannot save {args.output}: {exc}") from None


if __name__ == "__main__":
    main()
