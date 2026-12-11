"""Generate example scan and agent reports with a scripted model endpoint."""

import io
import json
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from openai import OpenAI

from llm_evaluation.__main__ import main
from llm_evaluation.settings import ModelSettings

SETTINGS = ModelSettings("https://example.invalid/v1", "scripted-demo", "demo-key", Decimal("1"), Decimal("2"))


def answer(rule, severity, evidence, reason):
    return {"content": json.dumps({
        "requirement_id": rule, "severity": severity, "evidence_ids": evidence, "reason": reason,
    })}


def tool(name, args, turn):
    return {"tool_calls": [{
        "id": f"inventory-call-{turn}", "type": "function",
        "function": {"name": name, "arguments": json.dumps({"dataset": "fallback", **args})},
    }]}


def agent_reply(messages):
    step = sum(message["role"] == "tool" for message in messages)
    if step == 0:
        return tool("search_requirements", {"query": "profile missing values", "limit": 1}, step)
    if step < 3:
        source = "primary" if step == 1 else "backup"
        return tool("read_inventory", {"source": source}, step)
    return answer("profile-missing-values", "medium", ["2"], "The backup shows a missing quantity in row 2.")


def respond(request):
    payload = json.loads(request.content)
    messages = payload["messages"]
    if "tools" in payload:
        reply = agent_reply(messages)
    else:
        check = json.loads(messages[-1]["content"])["check"]
        # The two imperfect replies show how row-level metrics explain a failed exact match.
        reply = {
            "profile": answer("profile-missing-values", "medium", ["5"], "Row 5 has a missing quantity."),
            "duplicates": answer("duplicates-exact-rows", "medium", ["1"], "Row 1 matches another row."),
            "outliers": answer("outliers-iqr", "high", ["6", "99"], "These rows fall outside the quantity bounds."),
        }[check]
    return httpx.Response(200, json={
        "id": "scripted-reply", "object": "chat.completion", "model": SETTINGS.model, "created": 0,
        "choices": [{
            "index": 0, "message": {"role": "assistant", **reply},
            "finish_reason": "tool_calls" if "tool_calls" in reply else "stop",
        }],
        "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
    })


def model_client(_settings):
    return OpenAI(base_url=SETTINGS.base_url, api_key=SETTINGS.api_key,
                  http_client=httpx.Client(transport=httpx.MockTransport(respond)))


def generate() -> None:
    with (
        TemporaryDirectory() as directory,
        patch("llm_evaluation.scan.load_model_settings", return_value=SETTINGS),
        patch("llm_evaluation.agent.load_model_settings", return_value=SETTINGS),
        patch("llm_evaluation.runner.open_model_client", side_effect=model_client),
        patch("llm_evaluation.agent.open_model_client", side_effect=model_client),
        redirect_stdout(io.StringIO()),
    ):
        dataset = Path(directory) / "demo-inventory.csv"
        dataset.write_text("sku,quantity\na,10\nb,10\nc,11\na,10\nd,\ne,100\nf,11\n", encoding="utf-8")
        output = ["--report-dir", "reports/examples"]
        scan_status = main(["scan", "--dataset", str(dataset), *output])
        agent_status = main(["agent", "--scenario", "fallback", *output])
    if (scan_status, agent_status) != (1, 0):
        raise RuntimeError(f"Unexpected demo exit codes ({scan_status}, {agent_status}).")
    print("Wrote both example reports under reports/examples/.")


if __name__ == "__main__":
    generate()
