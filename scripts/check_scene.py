"""Run with python scripts/check_scene.py from the project root."""

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, create_autospec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.dialogue import DialogueActor, DialogueEvent, DialogueStory, DialogueWorld
from app.dialogue.fact import DialogueFactEvent, Observation, Speech
from app.dialogue.store import load, save
from core.store import json
from core.narrator.gmc import GMCLoop
from core.narrator.gmc.event import GMCEvent
from core.narrator.gmc.role import GameMaster, Participant
from core.narrator.gmc.situation import Situation
from core.stage.entity import Event


class Actor(Participant):
    def __init__(self, intention: str):
        self.intention = intention
        self.seen: list[str] = []

    def perceive(self, *, event: Event) -> None:
        self.seen.append(event.description())

    def desire(self) -> str:
        return self.intention

    def experience(self, *, event: Event) -> None:
        self.seen.append(event.description())


class SceneChecks(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 6, 1, 16, 30)

    def test_scene_shares_one_time(self):
        alice, bob = Actor("Collect papers"), Actor("Leave")
        stage = Situation(self.start, "Classroom", [alice, bob])
        event = GMCEvent(
            self.start,
            "Rain blows through the open window. As Alice reaches for the "
            "scattering papers, Bob turns for the door. Their elbows knock "
            "together and Alice’s umbrella clatters to the floor.",
        )
        self.assertIs(stage.time, self.start)
        self.assertIs(event.start(), stage.time)

    def test_loop_collects_desires_and_limits_disclosure(self):
        alice, bob = Actor("Hide a letter"), Actor("Watch the rain")
        gm = create_autospec(GameMaster, instance=True)

        def scene(number: int) -> tuple[Situation, Event]:
            stage = Situation(self.start, "Classroom", [alice, bob])
            return stage, GMCEvent(self.start, f"Rain and a letter, round {number}")

        opening = scene(0)
        gm.initialize.return_value = opening
        gm.resolve.side_effect = [scene(1), scene(2)]
        gm.narrow.side_effect = lambda *, participant, situation, event: (
            event.description() if participant is alice else "Rain"
        )
        loop = GMCLoop(gm)
        with self.assertRaises(RuntimeError):
            loop.step()
        loop.initialize()
        loop.step()
        gm.resolve.assert_called_once_with(
            situation=opening[0], event=opening[1],
            desires=[(alice, "Hide a letter"), (bob, "Watch the rain")],
        )
        loop.step()
        self.assertEqual(bob.seen, ["Rain"] * 4)
        self.assertEqual(alice.seen, [f"Rain and a letter, round {i}" for i in (0, 1, 1, 2)])
        self.assertEqual(gm.narrow.call_count, 6)

    def test_loop_preserves_story_time_in_participant_views(self):
        for seconds in (0, 1200):
            with self.subTest(seconds=seconds):
                actor = Mock(wraps=Actor("Wait"))
                gm = create_autospec(GameMaster, instance=True)
                later = self.start + timedelta(seconds=seconds)
                gm.initialize.return_value = (
                    Situation(self.start, "Classroom", [actor]),
                    GMCEvent(self.start, "Rain begins."),
                )
                gm.resolve.return_value = (
                    Situation(later, "Classroom", [actor]),
                    GMCEvent(later, "Rain continues."),
                )
                gm.narrow.return_value = "Rain"
                loop = GMCLoop(gm)
                loop.initialize()
                loop.step()
                self.assertEqual(actor.perceive.call_args.kwargs["event"].start(), self.start)
                self.assertEqual(actor.experience.call_args.kwargs["event"].start(), later)


class StoreChecks(unittest.TestCase):
    def test_round_trip_preserves_actor_identity_and_views(self):
        alice = DialogueActor("alice", "Alice", "Has an umbrella.")
        bob = DialogueActor("bob", "Bob", "Needs a ride.")
        story = DialogueStory(DialogueWorld("Rain", "School", [alice, bob]))
        start = datetime(2026, 6, 1, 16, 30)
        story.append(DialogueEvent(start, "Rain.", [bob]))
        event = DialogueFactEvent(start, "", [bob, alice], [
            Speech(alice, "一起走吗？"),
            Observation("Bus delayed.", (bob,)),
            Speech(bob, "Maybe.", ()),
        ], location="Classroom")
        story.append(event)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "stories" / "rain.json"
            save(story, path)
            restored = load(path)
        first, second = list(restored)
        a, b = restored.world.actors
        self.assertIs(type(first), DialogueEvent)
        self.assertIsInstance(second, DialogueFactEvent)
        self.assertEqual(second.location, "Classroom")
        self.assertEqual(second.start(), start)
        self.assertEqual(second.actors, [b, a])
        self.assertIs(second.facts[0].speaker, a)
        for before, after in [(alice, a), (bob, b)]:
            self.assertEqual(
                [m.to_dict() for m in event.messages_for(before)],
                [m.to_dict() for m in second.messages_for(after)],
            )

    def test_blank_fact_cannot_replace_a_readable_story(self):
        story = DialogueStory(DialogueWorld("Rain", "School", []))
        start = datetime(2026, 6, 1, 16, 30)
        story.append(DialogueFactEvent(start, "Rain.", [], [Observation("Rain.")]))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "story.json"
            save(story, path)
            story.append(DialogueFactEvent(start, "", [], [Observation("  ")]))
            with self.assertRaisesRegex(ValueError, "Empty fact content"):
                save(story, path)
            self.assertEqual(len(load(path).events), 1)

    def test_failed_write_keeps_previous_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "story.json"
            json.save({"round": 1}, path)
            with self.assertRaises(TypeError):
                json.save({"invalid": object()}, path)
            self.assertEqual(json.load(path), {"round": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main(verbosity=2)
