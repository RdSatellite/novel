"""Run with python scripts/check_scene.py from the project root."""

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, create_autospec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
