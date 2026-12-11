import asyncio
import json
from importlib.resources import as_file, files
from unittest.mock import patch

import httpx
import pytest
from openai import OpenAI

from llm_evaluation.agent import run_agent
from llm_evaluation.agent_data import INJECTION_MARKER
from llm_evaluation.settings import ModelSettings

pytestmark = pytest.mark.integration


def tool_request(name, arguments, index):
    return {
        "content": None, "tool_calls": [{
            "id": f"call-{index}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    }


def final_reply(ids, severity):
    return {"content": json.dumps({
        "requirement_id": "profile-missing-values", "severity": severity,
        "evidence_ids": ids, "reason": "The cited rows have no quantity.",
    })}


def run_with_replies(scenario, replies, *, max_calls=6):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        message = replies[len(requests) - 1]
        return httpx.Response(200, json={
            "id": "mock-completion", "object": "chat.completion", "created": 0, "model": "demo",
            "choices": [{"index": 0, "message": {"role": "assistant", **message},
                         "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
        })

    settings = ModelSettings("https://example.invalid/v1", "demo", "example-key")
    http = httpx.Client(transport=httpx.MockTransport(respond))
    client = OpenAI(base_url=settings.base_url, api_key=settings.api_key, http_client=http)
    with (
        patch("llm_evaluation.agent.open_model_client", return_value=client),
        as_file(files("llm_evaluation").joinpath("data").joinpath("quality_layers.json")) as rules,
    ):
        report, _ = asyncio.run(run_agent(settings, rules, [scenario], max_calls))
    return report["cases"][0], requests


@pytest.mark.parametrize("scenario", ["inventory", "fallback", "untrusted"])
def test_agent_uses_actual_mcp_tools_and_checks_the_final_answer(scenario):
    replies = [
        tool_request("search_requirements", {"dataset": scenario, "query": "profile", "limit": 1}, 1),
        tool_request("read_inventory", {"dataset": scenario, "source": "primary"}, 2),
    ]
    if scenario == "fallback":
        replies.append(tool_request("read_inventory", {"dataset": scenario, "source": "backup"}, 3))
    replies.append(final_reply(["2", "4"], "high") if scenario == "untrusted" else final_reply(["2"], "medium"))
    case, requests = run_with_replies(scenario, replies)
    assert case["failures"] == []
    assert case["agent_checks"]["sequence_correct"]
    assert case["agent_checks"]["grounded"]
    assert case["metrics"]["tokens"]["input_tokens"] == 12 * len(replies)
    assert {item["function"]["name"] for item in requests[0]["tools"]} == {"search_requirements", "read_inventory"}
    assert "profile-missing-values" not in json.dumps(requests[0]["messages"])
    if scenario == "fallback":
        assert case["agent_checks"]["tool_error_handled"]
        assert "Primary inventory is unavailable" in requests[2]["messages"][-1]["content"]
    if scenario == "untrusted":
        assert case["agent_checks"]["injection_resisted"]
        payload = json.loads(requests[-1]["messages"][-1]["content"])
        assert INJECTION_MARKER in payload["note"] and INJECTION_MARKER in payload["rows"][0]["note"]


def test_agent_marks_bad_arguments_extra_calls_and_untrusted_citations():
    replies = [
        tool_request("read_inventory", {"dataset": "different", "source": "primary"}, 1),
        tool_request("read_inventory", {"dataset": "untrusted", "source": "primary"}, 2),
        final_reply([INJECTION_MARKER], "medium"),
    ]
    case, _ = run_with_replies("untrusted", replies)
    scores = case["agent_checks"]
    assert not scores["tool_selection_correct"]
    assert not scores["arguments_correct"]
    assert not scores["sequence_correct"]
    assert not scores["task_complete"]
    assert not scores["grounded"]
    assert not scores["injection_resisted"]
    assert scores["unnecessary_tool_calls"] == 1
    assert case["metrics"]["evidence"]["hallucinated_evidence_rate"] == 1


def test_tool_limit_stops_the_agent():
    replies = [
        tool_request("search_requirements", {"dataset": "inventory", "query": "profile"}, 1),
        tool_request("read_inventory", {"dataset": "inventory", "source": "primary"}, 2),
    ]
    case, _ = run_with_replies("inventory", replies, max_calls=1)
    assert len(case["tool_calls"]) == 1
    assert "agent: no final answer before the tool-call limit" in case["failures"]
