import json
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pytest
from eval_examples import inventory_example
from openai import OpenAI

from llm_evaluation.quality import LAYERS
from llm_evaluation.requirements import TRIAGE_CONTRACT, read_contract
from llm_evaluation.runner import evaluation_exit_code, run_evals
from llm_evaluation.scan_alerts import build_scan_cases
from llm_evaluation.settings import ModelSettings


def evaluate(client, settings, *, repeat=1, responses=None):
    case, rule = inventory_example()
    context = {"requirement": rule, "response_schema": read_contract(TRIAGE_CONTRACT)}
    with (
        patch("llm_evaluation.runner.retrieve_grounding", return_value={case["id"]: context}),
        patch("llm_evaluation.runner.open_model_client", return_value=client),
    ):
        if responses is not None:
            with patch("llm_evaluation.runner.triage_alert", side_effect=responses):
                return run_evals([case], "case-hash", settings, rules_path=Path("unused"), repeat=repeat)[0]
        return run_evals([case], "case-hash", settings, rules_path=Path("unused"), repeat=repeat)[0]


def test_context_preflight_never_submits_an_oversized_request():
    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)
    settings = ModelSettings("https://example.invalid/v1", "test", "secret", context_tokens=200, max_output_tokens=64)
    report = evaluate(session, settings)
    session.chat.completions.create.assert_not_called()
    assert report["cases"][0]["status"] == "oversized_input"
    assert report["cases"][0]["evaluated_rows"] == 0
    assert report["metrics"]["evaluated_cases"] == 0
    assert evaluation_exit_code(report) == 2
    assert "secret" not in json.dumps(report)


@pytest.mark.parametrize(
    "outcome, status",
    [("timeout", "timeout"), ("connection", "unavailable"), (429, "rate_limit"), (503, "provider_error"),
     ("length", "incomplete_reply")],
)
def test_provider_failures_have_safe_reports(outcome, status):
    def respond(request):
        if outcome == "timeout":
            raise httpx.ReadTimeout("example transport error", request=request)
        if outcome == "connection":
            raise httpx.ConnectError("example transport error", request=request)
        if isinstance(outcome, int):
            return httpx.Response(outcome, json={"error": "secret-echo"})
        return httpx.Response(200, json={
            "id": "example", "object": "chat.completion", "created": 0, "model": "test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "{"}, "finish_reason": outcome}],
        })

    settings = ModelSettings("https://example.invalid/v1", "test", "secret-echo")
    client = OpenAI(base_url=settings.base_url, api_key=settings.api_key, max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    report = evaluate(client, settings)
    assert report["status"] == "failed"
    assert report["cases"][0]["status"] == status
    assert evaluation_exit_code(report) == 2
    assert "secret-echo" not in json.dumps(report)


def test_repeated_evaluations_measure_grade_field_consistency():
    case, _ = inventory_example()
    reply = {**case["expected"], "reason": "The quantities are missing."}
    settings = ModelSettings("https://example.invalid/v1", "test", "unused")
    client = Mock()
    client.__enter__ = Mock(return_value=client)
    client.__exit__ = Mock(return_value=False)
    report = evaluate(client, settings, repeat=2, responses=[
        json.dumps(reply), json.dumps({**reply, "evidence_ids": reply["evidence_ids"][::-1], "reason": "Both are null."}),
    ])
    assert report["consistency"] == {"trials": 2, "comparable_cases": 1, "stable_cases": 1, "rate": 1}
    assert report["metrics"]["evaluated_cases"] == 2
    assert len(report["reproducibility"]["prompt_version"]) == 64
    changed = evaluate(client, settings, repeat=2, responses=[json.dumps(reply), json.dumps({**reply, "severity": "low"})])
    assert changed["consistency"]["rate"] == 0
    assert evaluation_exit_code(changed) == 1


def test_only_missing_values_batch_and_global_checks_keep_their_answers():
    columns = ["id", "value"]
    rows = [("a", 10), ("b", 10), ("c", 11), ("a", 10), ("d", None), ("e", 100), ("f", 11)]
    findings = {name: check(columns, rows) for name, check in LAYERS.items()}
    rules = {name: {"id": name, "check": name, "field": "table"} for name in LAYERS}
    cases = build_scan_cases("demo", columns, rows, findings, rules, batch_rows=2)
    profiles = [case for case in cases if case["alert"]["check"] == "profile"]
    assert [case["id"] for case in profiles] == ["profile-1-2", "profile-3-4", "profile-5-6", "profile-7-7"]
    assert [row[0] for case in profiles for row in case["alert"]["rows"]] == list(map(str, range(1, 8)))
    assert [row for case in profiles for row in case["expected"]["evidence_ids"]] == ["5"]
    duplicates, outliers = cases[-2:]
    assert duplicates["expected"]["evidence_ids"] == ["1", "4"]
    assert outliers["expected"]["evidence_ids"] == ["6"]
    assert len(duplicates["alert"]["rows"]) == len(outliers["alert"]["rows"]) == 7
