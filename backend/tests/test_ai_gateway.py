"""Chat and embedding clients point at the Vercel AI Gateway with the gateway key."""

import unittest
from unittest.mock import patch

from app.services.ai_gateway import DEFAULT_BASE_URL, EMBEDDING_MODEL, chat_model, embeddings, gateway_api_key

MODULE = "app.services.ai_gateway"


class TestAiGateway(unittest.TestCase):
    def setUp(self):
        patcher = patch(f"{MODULE}.load_dotenv")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_chat_model_uses_gateway_url_key_and_provider_model_id(self):
        with patch.dict("os.environ", {"VERCEL_AI_GATEWAY_API_KEY": "vck-test"}, clear=False):
            llm = chat_model("openai/gpt-4o-mini", temperature=0, max_tokens=900)
        self.assertEqual(llm.model_name, "openai/gpt-4o-mini")
        self.assertEqual(llm.openai_api_base, DEFAULT_BASE_URL)
        self.assertEqual(llm.openai_api_key.get_secret_value(), "vck-test")
        self.assertEqual(llm.max_tokens, 900)

    def test_base_url_can_be_overridden(self):
        env = {"VERCEL_AI_GATEWAY_API_KEY": "vck-test", "AI_GATEWAY_BASE_URL": "http://localhost:9999/v1"}
        with patch.dict("os.environ", env, clear=False):
            self.assertEqual(chat_model("openai/gpt-4o-mini").openai_api_base, "http://localhost:9999/v1")

    def test_deepseek_is_asked_not_to_think_and_other_models_are_left_alone(self):
        with patch.dict("os.environ", {"VERCEL_AI_GATEWAY_API_KEY": "vck-test"}, clear=False):
            deepseek = chat_model("deepseek/deepseek-v4.1-flash-1214", temperature=0)
            own = chat_model("deepseek/deepseek-v4.1-flash-1214", extra_body={"reasoning": {"enabled": True}})
            other = chat_model("openai/gpt-4o-mini", temperature=0)
        self.assertEqual(deepseek._get_request_payload("hi")["extra_body"], {"reasoning": {"enabled": False}})
        self.assertEqual(own.extra_body, {"reasoning": {"enabled": True}})
        self.assertNotIn("extra_body", other._get_request_payload("hi"))

    def test_embeddings_send_text_not_token_ids(self):
        with patch.dict("os.environ", {"VERCEL_AI_GATEWAY_API_KEY": "vck-test"}, clear=False):
            client = embeddings()
        self.assertEqual(client.model, EMBEDDING_MODEL)
        self.assertEqual(client.openai_api_base, DEFAULT_BASE_URL)
        self.assertFalse(client.check_embedding_ctx_length)

    def test_missing_key_reads_as_empty(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(gateway_api_key(), "")


if __name__ == "__main__":
    unittest.main()
