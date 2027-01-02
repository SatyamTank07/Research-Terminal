"""How a prompt and a reply are written down for the admin; tests/auth/test_run_activity.py has the saving."""

import json
import time
import unittest

from app.services.ai_texts import _stored, prompt_text, reply_text
from tests.test_ai_usage import CHAT_REPLY, EMBEDDING_REPLY


class PromptTests(unittest.TestCase):
    def test_every_message_stands_under_its_role(self):
        sent = {"model": "m", "messages": [{"role": "system", "content": "Be exact."},
                                           {"role": "user", "content": [{"type": "text", "text": "Which moat?"}]}]}
        self.assertEqual(prompt_text(sent), "[system]\nBe exact.\n\n[user]\nWhich moat?")

    def test_a_demanded_reply_format_is_part_of_it(self):
        sent = {"messages": [{"role": "user", "content": "Write"}], "response_format": {"type": "json_schema", "name": "Report"}}
        self.assertIn('[response format]\n{\n  "type": "json_schema"', prompt_text(sent))

    def test_a_decision_shows_its_text_and_its_questions(self):
        text = prompt_text({"input": "Total debt 45,492", "questions": [{"name": "debt", "instructions": "Which line?"}]})
        self.assertTrue(text.startswith("[input]\nTotal debt 45,492\n\n[questions]\n"))
        self.assertIn("Which line?", text)

    def test_an_embedding_shows_its_texts(self):
        self.assertEqual(prompt_text({"input": ["revenue", "margin"]}), "[input]\nrevenue\n\nmargin")


class ReplyTests(unittest.TestCase):
    def test_the_answer_of_each_kind_of_call(self):
        self.assertEqual(reply_text(CHAT_REPLY), "ok")
        self.assertIsNone(reply_text(EMBEDDING_REPLY))
        self.assertEqual(json.loads(reply_text({"answers": [{"name": "debt", "choice": "a"}]})), [{"name": "debt", "choice": "a"}])

    def test_a_reply_through_a_tool_and_an_empty_one(self):
        through_tool = {"choices": [{"message": {"content": None, "tool_calls": [{"function": {"arguments": '{"a": 1}'}}]}}]}
        self.assertEqual(reply_text(through_tool), '{"a": 1}')
        self.assertEqual(reply_text({"choices": [{"message": {"content": None}}]}), "")


class StoredTests(unittest.TestCase):
    def test_keys_are_hidden_and_ordinary_words_are_not(self):
        self.assertEqual(_stored("my key is vck_abcdef123456\x00, risk-free rate"), "my key is ***, risk-free rate")

    def test_a_long_prompt_is_read_quickly(self):
        started = time.monotonic()
        _stored("x" * 300_000 + "://" + "y" * 300_000)
        self.assertLess(time.monotonic() - started, 1)
