import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from llm_evaluation.provider import assess_alert, assess_chat_alert
from llm_evaluation.settings import load_model_settings


class ProviderTests(unittest.TestCase):
    def test_custom_endpoint_cannot_inherit_a_key_from_a_different_provider(self):
        environment = {
            "AI_BASE_URL": "https://example.invalid/v1",
            "AI_MODEL": "test-model",
            "OPENAI_API_KEY": "unrelated-value",
        }
        with patch.dict("os.environ", environment, clear=True), self.assertRaisesRegex(ValueError, "AI_API_KEY"):
            load_model_settings()

    def test_sends_only_the_alert_and_returns_raw_model_text(self):
        client = Mock()
        raw = "Plain text that the grader will reject."
        client.responses.create.return_value = SimpleNamespace(status="completed", output_text=raw)
        alert = {"check": "missing", "field": "customer_ref", "rows": [{"record_id": "r1"}]}

        assert assess_alert(client, model="example-model", prompt="Triage the alert.", alert=alert) == raw

        client.responses.create.assert_called_once_with(
            model="example-model",
            instructions="Triage the alert.",
            input=json.dumps(alert),
            store=False,
        )

    def test_incomplete_api_response_is_a_run_error(self):
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(status="incomplete")

        with self.assertRaisesRegex(RuntimeError, "status 'incomplete'"):
            assess_alert(client, model="example-model", prompt="Triage the alert.", alert={})

    def test_compatible_chat_sends_the_prompt_and_alert_as_separate_messages(self):
        client = Mock()
        raw = '{"severity":"low","reason":"No duplicates.","evidence_ids":[]}'
        choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=raw))
        client.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
        alert = {"check": "duplicate", "field": "order_ref", "rows": []}

        assert assess_chat_alert(client, model="example-model", prompt="Triage.", alert=alert) == raw

        client.chat.completions.create.assert_called_once_with(
            model="example-model",
            messages=[
                {"role": "system", "content": "Triage."},
                {"role": "user", "content": json.dumps(alert)},
            ],
            temperature=0,
            max_tokens=256,
        )

    def test_compatible_chat_truncation_is_a_run_error(self):
        client = Mock()
        choice = SimpleNamespace(finish_reason="length")
        client.chat.completions.create.return_value = SimpleNamespace(choices=[choice])

        with self.assertRaisesRegex(RuntimeError, "ended with 'length'"):
            assess_chat_alert(client, model="example-model", prompt="Triage.", alert={})
