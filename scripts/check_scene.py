"""Run with python scripts/check_scene.py from the project root."""

import sys
import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import create_autospec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.event import WorldEvent
from app.role import GameMaster, Participant
from app.loop.gmc import GMCLoop
from app.situation import Situation
from app.time import Time


class Actor(Participant):
    def __init__(self, intention: str):
        self.intention = intention
        self.seen: list[str] = []

    def perceive(self, *, event: WorldEvent) -> None:
        self.seen.append(event.description)

    def desire(self) -> str:
        return self.intention

    def experience(self, *, event: WorldEvent) -> None:
        self.seen.append(event.description)


class SceneChecks(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 6, 1, 16, 30)
        self.now = Time(0, self.start)

    def test_scene_shares_one_time(self):
        alice, bob = Actor("Collect papers"), Actor("Leave")
        stage = Situation(self.now, "Classroom", [alice, bob])
        event = WorldEvent(
            self.now,
            "Rain blows through the open window. As Alice reaches for the "
            "scattering papers, Bob turns for the door. Their elbows knock "
            "together and Alice’s umbrella clatters to the floor.",
        )
        self.assertIs(stage.time, self.now)
        self.assertIs(event.time, stage.time)

    def test_loop_collects_desires_and_limits_disclosure(self):
        alice, bob = Actor("Hide a letter"), Actor("Watch the rain")
        gm = create_autospec(GameMaster, instance=True)

        def scene(seq: int) -> tuple[Situation, WorldEvent]:
            time = Time(seq, self.start)
            stage = Situation(time, "Classroom", [alice, bob])
            return stage, WorldEvent(time, f"Rain and a letter, round {seq}")

        opening = scene(0)
        gm.initialize.return_value = opening
        gm.resolve.side_effect = [scene(1), scene(2)]
        gm.narrow.side_effect = lambda *, participant, situation, event: (
            event.description if participant is alice else "Rain"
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

    def test_rounds_can_share_a_timestamp_or_skip_ahead(self):
        reaction = self.now.advance(self.start)
        self.assertEqual(reaction, Time(1, self.start))
        later = self.start + timedelta(minutes=20)
        self.assertEqual(reaction.advance(later), Time(2, later))
        self.assertEqual(self.now, Time(0, self.start))

    def test_shared_time_is_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            self.now.seq = 3


if __name__ == "__main__":
    unittest.main(verbosity=2)
