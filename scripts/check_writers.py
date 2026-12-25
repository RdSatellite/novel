# check_writers.py verifies literary renderer inputs and output handling offline.

import json
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.dialogue import DialogueActor, DialogueEvent, DialogueStory, DialogueWorld
from app.dialogue.fact import DialogueFactEvent, Observation, Speech
from core.renderer import Renderer
from scripts.render_writers import WRITERS


class WriterChecks(unittest.TestCase):
    def setUp(self):
        self.actor = DialogueActor("a", "Alice", "She wants to stay.")
        self.cast = [self.actor]
        self.story = DialogueStory(DialogueWorld("Rain", "A school.", self.cast))
        self.time = datetime(2026, 6, 1, 16, 30)
        self.client = Mock()

    def test_common_record_distinct_voices(self):
        self.story.append(DialogueEvent(self.time, "The bell rings.", self.cast))
        self.story.append(DialogueFactEvent(self.time, "Hidden summary", self.cast, [
            Observation("Hidden observation", (self.actor,)),
            Speech(self.actor, "Wait."),
            Observation("It rains."),
        ]))
        self.client.send_structured.side_effect = lambda req: req["schema"](paragraphs=["A", "B"])
        for writer in WRITERS.values():
            renderer = writer(self.client)
            self.assertIsInstance(renderer, Renderer)
            self.assertIs(writer.story_type(), DialogueStory)
            self.assertEqual(renderer.render(self.story), "A\n\nB")
        messages = [c.args[0]["messages"] for c in self.client.send_structured.call_args_list]
        self.assertEqual(len(messages), 6)
        self.assertEqual(len({system.content for system, _ in messages}), 6)
        records = {user.content for _, user in messages}
        self.assertEqual(len(records), 1)
        raw = records.pop()
        self.assertNotIn("Hidden", raw)
        record = json.loads(raw)
        self.assertEqual(record["cast"][0]["description"], self.actor.description)
        opening, event = record["events"]
        self.assertEqual(opening["description"], "The bell rings.")
        self.assertEqual(event["facts"], [
            {"speaker": "a", "speech": "Wait."}, {"observation": "It rains."},
        ])

    def test_language_choice_preserves_record_and_style(self):
        self.story.append(DialogueEvent(self.time, "It rains.", self.cast))
        self.client.send_structured.side_effect = lambda req: req["schema"](paragraphs=["雨。"])
        languages = {"chekhov": "Russian", "kawabata": "Japanese", "proust": "French"}
        for name, writer in WRITERS.items():
            with self.subTest(writer=name):
                self.assertEqual(writer(self.client).render(self.story), "雨。")
                writer(self.client, story_language=True).render(self.story)
                native, source = [
                    call.args[0]["messages"] for call in self.client.send_structured.call_args_list[-2:]
                ]
                self.assertIn(f"directly in {languages.get(name, 'English')}.", native[0].content)
                self.assertIn("Use the language and period", source[0].content)
                for system, _ in (native, source):
                    self.assertTrue(system.content.endswith(writer.style))
                self.assertEqual(native[1].content, source[1].content)

    def test_no_request_without_public_events(self):
        renderer = WRITERS["austen"](self.client)
        self.assertEqual(renderer.render(self.story), "")
        self.story.append(DialogueFactEvent(self.time, "Hidden", self.cast, [
            Speech(self.actor, "Hidden", (self.actor,)),
        ]))
        self.assertEqual(renderer.render(self.story), "")
        self.client.send_structured.assert_not_called()

    def test_retry_empty_manuscripts(self):
        self.story.append(DialogueEvent(self.time, "It rains.", self.cast))
        replies = iter([[], [" "], ["Rain."]])
        self.client.send_structured.side_effect = lambda req: req["schema"](paragraphs=next(replies))
        self.assertEqual(WRITERS["proust"](self.client).render(self.story), "Rain.")
        self.assertEqual(self.client.send_structured.call_count, 3)


if __name__ == "__main__":
    unittest.main()
