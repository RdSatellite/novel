# render_writers.py runs a selection of literary renderers on one dialogue story.

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, APIConnectionError
from sgllm.llm.provider.deepseek import DeepSeek, ReasoningEffort, ThinkingType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import render
from app.dialogue.store import load


WRITERS = {
    "chekhov": render.ChekhovRenderer,
    "austen": render.AustenRenderer,
    "hemingway": render.HemingwayRenderer,
    "kawabata": render.KawabataRenderer,
    "ohenry": render.OHenryRenderer,
    "proust": render.ProustRenderer,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Render one story with six literary voices.")
    parser.add_argument("story", type=Path, help="Saved dialogue JSON")
    parser.add_argument("--writer", choices=WRITERS, action="append", help="Repeat to select writers")
    parser.add_argument("--story-language", action="store_true",
                        help="Use the source language instead of each writer's own language")
    parser.add_argument("-o", "--output", type=Path, help="Output directory (existing files skipped)")
    args = parser.parse_args()
    output = args.output or args.story.with_suffix(".writers")
    if not args.output and not args.story_language:
        output = output / "native"
    try:
        story = load(args.story)
        output.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    load_dotenv(ROOT / ".env", encoding="utf-8-sig")
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("API_KEY")
    if not key:
        parser.error("Set DEEPSEEK_API_KEY in the project .env file")
    client = DeepSeek(api_key=key)
    client.settings.thinking_type = ThinkingType.ENABLED
    client.settings.reasoning_effort = ReasoningEffort.LOW
    print(f"Model {client.settings.model} | {output}", flush=True)
    failed = []
    for name in dict.fromkeys(args.writer or WRITERS):
        path = output / f"{name}.txt"
        if path.exists():
            print(f"Skipping existing {path}", flush=True)
            continue
        try:
            prose = WRITERS[name](client, story_language=args.story_language).render(story)
            if not prose:
                raise SystemExit("No public events to render.")
            with path.open("x", encoding="utf-8") as file:
                print(prose, file=file)
            print(f"{name} | {len(prose)} characters", flush=True)
        except APIConnectionError as exc:
            raise SystemExit(f"DeepSeek connection failed ({type(exc).__name__})") from None
        except (APIError, ValueError, OSError) as exc:
            print(f"{name} failed ({type(exc).__name__})", file=sys.stderr)
            failed.append(name)
    if failed:
        raise SystemExit(f"Missing manuscripts: {', '.join(failed)}")


if __name__ == "__main__":
    main()
