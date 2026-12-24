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
from app.dialogue.fact.time import time_facts
from app.dialogue.store import load, save
from core.stage.fact.time import Elapse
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


class StoryChecks(unittest.TestCase):
    def test_history_uses_insertion_order(self):
        world = DialogueWorld("Rain", "School", [])
        story = DialogueStory(world)
        self.assertIsNone(story.opening)
        self.assertIsNone(story.latest)
        when = datetime(2026, 6, 1, 16, 30)
        first = DialogueEvent(when, "Rain.", [])
        second = DialogueEvent(when, "Wind.", [])
        story.append(first)
        story.append(second)
        story.events.clear()
        self.assertIs(story.opening, first)
        self.assertIs(story.latest, second)
        self.assertEqual(len(story), 2)
        guest = DialogueActor("guest", "Guest", "Outside the cast")
        with self.assertRaises(ValueError):
            DialogueStory(world, opening=DialogueEvent(when, "Rain.", [guest]))

    def test_authored_opening_and_one_resolution(self):
        from app.dialogue.narrator.gmc import DeepSeekGameMaster

        alice = DialogueActor("alice", "Alice", "Student")
        bob = DialogueActor("bob", "Bob", "Student")
        world = DialogueWorld("Rain", "School", [alice, bob])
        opening = DialogueFactEvent(
            datetime(2026, 6, 1, 16, 30), "Rain.", world.actors,
            [Observation("Rain.")], location="Classroom",
        )
        story = DialogueStory(world, opening=opening)
        client = Mock()
        gm = DeepSeekGameMaster(client, story, {"alice": "Wait", "bob": "Wait"})
        stage, event = gm.initialize()
        self.assertIs(event, story.opening)
        self.assertEqual(stage.location, "Classroom")
        self.assertEqual(client.mock_calls, [])

        passage = {
            "location": "Doorway",
            "facts": [
                {"kind": "speech", "speaker": "alice", "content": "Hi", "audience": None},
                {"kind": "observation", "speaker": None, "content": "Note", "audience": ["bob"]},
            ],
        }
        replies = iter([
            passage, {"observations": []},
            passage, {"observations": [{"index": 1, "extra_seconds": 2}]},
        ])
        client.send_structured.side_effect = lambda req: req["schema"].model_validate(next(replies))
        with self.assertRaisesRegex(ValueError, "Missing observation"):
            gm.resolve(
                situation=stage, event=event, desires=[(p, "Wait") for p in stage.participants],
            )
        self.assertIs(story.latest, opening)
        stage, event = gm.resolve(
            situation=stage, event=event, desires=[(p, "Wait") for p in stage.participants],
        )
        self.assertEqual(client.send_structured.call_count, 4)
        self.assertIsInstance(event, Elapse)
        self.assertEqual(event.elapse(), timedelta(seconds=3))
        self.assertEqual(stage.time, opening.start() + event.elapse())
        self.assertEqual(stage.time, event.start())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "story.json"
            save(story, path)
            restored = load(path).latest
            self.assertIsInstance(restored, DialogueFactEvent)
            self.assertEqual(restored.elapse(), event.elapse())
            self.assertEqual(restored.facts[1].elapse(), timedelta(seconds=2))
            self.assertEqual(restored.start(), event.start())
        self.assertIs(story.latest, event)
        self.assertEqual(len(story), 2)
        self.assertEqual(opening.location, "Classroom")
        self.assertEqual(event.location, "Doorway")
        with self.assertRaisesRegex(ValueError, "Observer must belong"):
            event.messages_for(DialogueActor("guest", "Guest", "Outside the cast"))
        self.assertEqual([m.content for m in event.messages_for()], ["Alice: Hi"])
        self.assertEqual([m.content for m in event.messages_for(alice)], ["Hi"])
        self.assertEqual([m.content for m in event.messages_for(bob)], ["Alice: Hi", "Note"])


class TimingChecks(unittest.TestCase):
    def test_speech_only(self):
        actor = DialogueActor("a", "A", "Student")
        client = Mock()
        facts = [Speech(actor, "x" * n) for n in (1, 15, 16)]
        timed = time_facts(client, facts)
        self.assertEqual([f.elapse().total_seconds() for f in timed], [1, 1, 2])
        self.assertEqual(client.mock_calls, [])

    def test_overlapping_and_sequential_actions(self):
        actor = DialogueActor("a", "A", "Student")
        facts = [Observation("Nods."), Speech(actor, "Yes."), Observation("Leaves.")]
        client = Mock()
        client.send_structured.side_effect = lambda req: req["schema"].model_validate({
            "observations": [{"index": 2, "extra_seconds": 4}, {"index": 0, "extra_seconds": 0}],
        })
        timed = time_facts(client, facts)
        self.assertEqual([f.elapse().total_seconds() for f in timed], [0, 1, 4])
        self.assertIs(timed[1], facts[1])
        client.send_structured.assert_called_once()

    def test_invalid_estimates(self):
        actor = DialogueActor("a", "A", "Student")
        client = Mock()
        for pairs in [[(0, -1)], [(0, 1.5)], [(0, True)], [(0, 1), (0, 2)], [(1, 2)], [(9, 0)]]:
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                client.send_structured.side_effect = lambda req: req["schema"].model_validate({
                    "observations": [{"index": i, "extra_seconds": s} for i, s in pairs],
                })
                time_facts(client, [Observation("Nods."), Speech(actor, "Yes.")])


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
        self.assertIs(restored.opening, first)
        self.assertIs(restored.latest, second)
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
