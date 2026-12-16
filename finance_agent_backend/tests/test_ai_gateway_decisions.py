"""Decision models' choice questions through the gateway's `/decisions` endpoint (OpenAI Decisions API shapes)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import openai

from app.services.ai_gateway import ChoiceAnswer, ChoiceQuestion, DecisionError, evaluate_choices

MODULE = "app.services.ai_gateway"
QUESTIONS = [
    ChoiceQuestion("q1", "Which row is total revenue for FY2025?", (("a", "Total revenues: 100"), ("b", "Other: 5"))),
    ChoiceQuestion("q2", "Which row is capex for FY2025?", (("a", "Purchases of property: 12"), ("b", "none of these"))),
]


def _response(answers):
    return {"model": "typesafe-ai/jev-1.14.0", "answers": answers, "usage": {"input_tokens": 10}}


def _choice(name, choice, probs):
    return {"type": "choice", "name": name, "choice": choice, "confidence": max(probs.values()),
            "probabilities": [{"value": v, "probability": p} for v, p in probs.items()]}


class EvaluateChoicesTests(unittest.TestCase):
    def setUp(self):
        for target in ("load_dotenv",):
            patcher = patch(f"{MODULE}.{target}")
            patcher.start()
            self.addCleanup(patcher.stop)
        env = patch.dict("os.environ", {"VERCEL_AI_GATEWAY_API_KEY": "vck-secret-key"}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        client_patch = patch(f"{MODULE}.OpenAI")
        self.client_cls = client_patch.start()
        self.addCleanup(client_patch.stop)
        self.create = self.client_cls.return_value.decisions.create

    def _returns(self, payload):
        self.create.return_value = MagicMock(model_dump=MagicMock(return_value=payload))

    def test_request_carries_model_input_and_every_question_with_choices_in_order(self):
        self._returns(_response([_choice("q1", "a", {"a": 0.9, "b": 0.1}), _choice("q2", "a", {"a": 0.7, "b": 0.3})]))
        evaluate_choices("typesafe-ai/jev-1.14.0", "STATEMENTS", QUESTIONS)
        kwargs = self.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "typesafe-ai/jev-1.14.0")
        self.assertEqual(kwargs["input"], "STATEMENTS")
        first = kwargs["questions"][0]
        self.assertEqual(first["type"], "choice")
        self.assertEqual(first["name"], "q1")
        self.assertEqual(first["instructions"], "Which row is total revenue for FY2025?")
        self.assertEqual([c["value"] for c in first["choices"]], ["a", "b"])
        self.assertEqual(first["choices"][0]["description"], "Total revenues: 100")
        self.assertEqual(self.client_cls.call_args.kwargs["base_url"], "https://ai-gateway.vercel.sh/v1")

    def test_answers_are_read_by_question_name_and_option_value(self):
        self._returns(_response([_choice("q2", "b", {"b": 0.6, "a": 0.4}), _choice("q1", "a", {"a": 0.9, "b": 0.1})]))
        answers = evaluate_choices("m", "S", QUESTIONS)
        self.assertEqual(answers["q1"], ChoiceAnswer("q1", {"a": 0.9, "b": 0.1}, "a"))
        self.assertEqual(answers["q2"].probabilities["a"], 0.4)
        self.assertEqual(answers["q2"].top, "b")

    def test_unknown_option_values_are_dropped(self):
        self._returns(_response([_choice("q1", "z", {"z": 0.5, "a": 0.5})]))
        answer = evaluate_choices("m", "S", QUESTIONS)["q1"]
        self.assertEqual(answer.probabilities, {"a": 0.5})
        self.assertIsNone(answer.top)

    def test_missing_and_refused_questions_are_absent(self):
        self._returns(_response([{"type": "refusal", "name": "q1"}]))
        self.assertEqual(evaluate_choices("m", "S", QUESTIONS), {})

    def test_api_error_timeout_and_malformed_response_raise_decision_error(self):
        request = httpx.Request("POST", "https://ai-gateway.vercel.sh/v1/decisions")
        for failure in (openai.APITimeoutError(request=request),
                        openai.APIConnectionError(message="down", request=request)):
            self.create.side_effect = failure
            with self.assertRaises(DecisionError):
                evaluate_choices("m", "S", QUESTIONS)
        self.create.side_effect = None
        self._returns({"answers": "not a list"})
        with self.assertRaises(DecisionError):
            evaluate_choices("m", "S", QUESTIONS)

    def test_the_api_key_never_appears_in_the_error(self):
        request = httpx.Request("POST", "https://ai-gateway.vercel.sh/v1/decisions")
        self.create.side_effect = openai.APIConnectionError(message="bad key vck-secret-key", request=request)
        with self.assertRaises(DecisionError) as caught:
            evaluate_choices("m", "S", QUESTIONS)
        self.assertNotIn("vck-secret-key", str(caught.exception))

    def test_cache_answers_repeat_calls_without_a_request(self):
        self._returns(_response([_choice("q1", "a", {"a": 0.9, "b": 0.1})]))
        with tempfile.TemporaryDirectory() as folder:
            first = evaluate_choices("m", "S", QUESTIONS, cache_dir=Path(folder))
            second = evaluate_choices("m", "S", QUESTIONS, cache_dir=Path(folder))
            self.assertEqual(first, second)
            self.assertEqual(self.create.call_count, 1)
            evaluate_choices("m", "S", QUESTIONS[:1], cache_dir=Path(folder))
            self.assertEqual(self.create.call_count, 2)


if __name__ == "__main__":
    unittest.main()
