"""The single tool-free LLM completion shared by the agents, its JSON variant and the JSON parser."""

import json
import unittest
from unittest.mock import MagicMock, patch

import httpx2
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.shared.llm_call import UnreadableReply, complete_json, complete_once, parse_json_content
from app.services import ai_gateway

MODULE = "app.agents.shared.llm_call"


class TestCompleteOnce(unittest.TestCase):
    def _call(self, **kwargs):
        llm = MagicMock()
        llm.invoke.return_value.content = "reply"
        with patch(f"{MODULE}.chat_model", return_value=llm) as chat:
            out = complete_once("openai/gpt-4o-mini", "user text", **kwargs)
        self.assertEqual(chat.call_args.args, ("openai/gpt-4o-mini",))
        return out, chat.call_args.kwargs, llm.invoke.call_args

    def test_minimal_call_has_no_system_prompt_cap_or_json_mode(self):
        out, llm_kwargs, invoke = self._call()
        self.assertEqual(out, "reply")
        self.assertEqual(llm_kwargs, {"temperature": 0, "max_retries": 5})
        self.assertEqual(invoke.args[0], [HumanMessage(content="user text")])
        self.assertEqual(invoke.kwargs["config"], {})

    def test_system_prompt_cap_json_mode_and_callbacks_pass_through(self):
        cb = object()
        _, llm_kwargs, invoke = self._call(system_prompt="sys", max_tokens=900, max_retries=3, json_mode=True, callbacks=[cb])
        self.assertEqual(llm_kwargs, {
            "temperature": 0, "max_retries": 3, "max_tokens": 900,
            "model_kwargs": {"response_format": {"type": "json_object"}},
        })
        self.assertEqual(invoke.args[0], [SystemMessage(content="sys"), HumanMessage(content="user text")])
        self.assertEqual(invoke.kwargs["config"], {"callbacks": [cb]})


# A judge that wrote "1," for a number in the thousands: JSON mode allows only blanks after it, up to the limit.
STALLED = '{"corrections": [], "normalization_adjustments": [{"fiscal_year": 2025, "amount": 1,' + " " * 400


class TestCompleteJson(unittest.TestCase):
    """Through the real client, with the gateway's answers replaced: (reply text, finish reason) in order."""

    def _call(self, *answers, status=200):
        self.sent = []
        queue = list(answers)

        def send(client, request, **kwargs):
            self.sent.append(json.loads(request.read()))
            if status != 200:
                return httpx2.Response(status, json={"error": {"message": "refused"}}, request=request)
            text, finish = queue.pop(0)
            return httpx2.Response(200, request=request, json={
                "id": "r", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })

        nowhere = {"base_url": "http://127.0.0.1:9/v1", "api_key": "test"}
        with patch.object(ai_gateway, "_gateway_kwargs", return_value=nowhere), \
                patch.object(httpx2.Client, "send", send):
            return complete_json("m", "Reply in JSON", max_tokens=2_000, max_retries=0)

    def _modes(self):
        return ["response_format" in body for body in self.sent]

    def test_a_whole_object_takes_one_limited_call_in_json_mode(self):
        self.assertEqual(self._call(('{"corrections": []}', "stop")), '{"corrections": []}')
        self.assertEqual(self._modes(), [True])
        self.assertEqual(self.sent[0]["max_completion_tokens"], 2_000)

    def test_a_reply_stalled_on_blanks_is_asked_for_again_without_json_mode(self):
        reply = self._call((STALLED, "length"), ('```json\n{"corrections": []}\n```', "stop"))
        self.assertEqual(parse_json_content(reply), {"corrections": []})
        self.assertEqual(self._modes(), [True, False])
        self.assertEqual(self.sent[1]["max_completion_tokens"], 2_000)

    def test_a_reply_without_an_object_is_asked_for_again(self):
        self.assertEqual(self._call(("", "stop"), ('{"a": 1}', "stop")), '{"a": 1}')

    def test_an_empty_object_is_an_answer(self):
        self.assertEqual(self._call(("{}", "stop")), "{}")
        self.assertEqual(self._modes(), [True])

    def test_two_cut_off_replies_raise(self):
        with self.assertRaisesRegex(UnreadableReply, "cut off at 2000 tokens"):
            self._call((STALLED, "length"), (STALLED, "length"))
        self.assertEqual(len(self.sent), 2)

    def test_a_cut_off_plain_reply_raises_even_when_its_text_parses(self):
        with self.assertRaises(UnreadableReply):
            self._call((STALLED, "length"), ('{"a": 1}', "length"))

    def test_a_failed_call_is_not_asked_again(self):
        with self.assertRaises(Exception) as caught:
            self._call(status=402)
        self.assertNotIsInstance(caught.exception, UnreadableReply)
        self.assertEqual(len(self.sent), 1)


class TestParseJsonContent(unittest.TestCase):
    def test_plain_json_object_is_parsed(self):
        self.assertEqual(parse_json_content('{"a": 1}'), {"a": 1})

    def test_code_fences_are_stripped(self):
        self.assertEqual(parse_json_content('```json\n{"a": 1}\n```'), {"a": 1})

    def test_outermost_object_is_recovered_from_surrounding_prose(self):
        self.assertEqual(parse_json_content('Here it is: {"a": {"b": 2}} done.'), {"a": {"b": 2}})

    def test_list_of_content_parts_is_joined(self):
        self.assertEqual(parse_json_content([{"text": '{"a": '}, "1}"]), {"a": 1})

    def test_anything_but_a_json_object_gives_an_empty_dict(self):
        for raw in ("[1, 2]", "not json {broken", "", None, 42):
            with self.subTest(raw=raw):
                self.assertEqual(parse_json_content(raw), {})


if __name__ == "__main__":
    unittest.main()
