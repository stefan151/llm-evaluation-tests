"""Look up the rules, call the model, and grade each reply."""

import asyncio
import json
import logging
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from openai import OpenAIError

from llm_evaluation.cases import fingerprint
from llm_evaluation.metrics import aggregate_metrics, case_metrics
from llm_evaluation.provider import ModelRequestError, open_model_client, prompt_for_alert, request_failure, triage_alert
from llm_evaluation.rag import retrieve_grounding
from llm_evaluation.settings import ModelSettings
from llm_evaluation.summary import compare_reply
from llm_evaluation.validator import review_response

LOGGER = logging.getLogger(__name__)


def _evaluate_case(client, case: dict, context: dict, settings: ModelSettings, api: str, prompt: str) -> tuple[dict, dict]:
    case_id = case["id"]
    alert = case["alert"]
    expected = case["expected"]
    found = (context["requirement"] or {}).get("id")
    retrieved = found == expected["requirement_id"]
    LOGGER.debug("Rule for case %r: expected=%r, retrieved=%r", case_id, expected["requirement_id"], found)
    status, raw, response, elapsed = "completed", "", None, None
    usage: dict[str, int] = {}
    if not retrieved:
        status = "retrieval_error"
        failures = [f"retrieval: expected rule {expected['requirement_id']!r}, got {found!r}"]
    else:
        LOGGER.debug("Sending case %r (%d rows) to model %r using %s and the %s prompt",
                     case_id, len(alert["rows"]), settings.model, api, prompt)
        started = perf_counter()
        try:
            raw = triage_alert(client, model=settings.model, alert=alert, api=api, prompt_name=prompt,
                               context=context, usage=usage, settings=settings)
        except (OpenAIError, ModelRequestError) as error:
            status, message = request_failure(error)
            failures = [f"{status}: {message}"]
            if status != "oversized_input":
                elapsed = perf_counter() - started
        else:
            elapsed = perf_counter() - started
            LOGGER.debug("Received reply for case %r in %.2f seconds (%d characters)", case_id, elapsed, len(raw))
            response, failures = review_response(raw, case, schema=context["response_schema"])

    if status != "completed":
        LOGGER.warning("Case %r stopped (%s)", case_id, failures[0])
    LOGGER.debug("Case %r: %s (%d failed checks)", case_id, "FAIL" if failures else "PASS", len(failures))
    metrics = case_metrics(case, response, failures, retrieved=retrieved, latency=elapsed,
                           usage=usage, settings=settings, evaluated=status == "completed")
    outcome = None
    if response is not None and metrics["schema_compliant"]:
        outcome = fingerprint([response["requirement_id"], response["severity"], sorted(response["evidence_ids"])])
    result = {
        "id": case_id, "raw_reply": raw, "failures": failures, "status": status,
        "input_rows": len(alert["rows"]),
        "evaluated_rows": len(alert["rows"]) if status == "completed" else 0,
        "outcome_hash": outcome, "metrics": metrics,
    }
    return result, {"model_seconds": elapsed or 0.0, "comparison": compare_reply(expected, response)}


def model_metadata(settings: ModelSettings) -> dict:
    return {
        "model": settings.model,
        "temperature": 0,
        "context_tokens": settings.context_tokens,
        "max_output_tokens": settings.max_output_tokens,
        "input_usd_per_million": str(settings.input_price) if settings.input_price is not None else None,
        "output_usd_per_million": str(settings.output_price) if settings.output_price is not None else None,
    }


def all_results(report: dict) -> list[dict]:
    return report["cases"] + [case for trial in report.get("repetitions", []) for case in trial]


def evaluation_status(results: list[dict]) -> str:
    completed = sum(case.get("status", "completed") == "completed" for case in results)
    if completed == len(results):
        return "complete"
    return "partial" if completed else "failed"


def consistency(trials: list[list[dict]]) -> dict:
    by_case: dict[str, list[str | None]] = {}
    for trial in trials:
        for case in trial:
            by_case.setdefault(case["id"], []).append(case["outcome_hash"])
    comparable = [values for values in by_case.values() if len(values) == len(trials) and all(values)]
    stable = sum(len(set(values)) == 1 for values in comparable)
    return {"trials": len(trials), "comparable_cases": len(comparable), "stable_cases": stable,
            "rate": stable / len(comparable) if comparable else None}


def record_trials(report: dict, trials: list[list[dict]]) -> None:
    results = [case for trial in trials for case in trial]
    report.update(cases=trials[0], status=evaluation_status(results),
                  metrics=aggregate_metrics([case["metrics"] for case in results]))
    if len(trials) > 1:
        report["repetitions"] = trials[1:]
        report["consistency"] = consistency(trials)


def run_evals(
    cases: list[dict], case_hash: str, settings: ModelSettings, api="chat", prompt="candidate", *,
    rules_path: Path, repeat: int = 1,
) -> tuple[dict, dict[str, dict]]:
    """Grade the same cases in each trial. Keep the first trial for report comparison."""
    if repeat < 1:
        raise ValueError("Repeat count must be positive.")
    alerts = {case["id"]: case["alert"] for case in cases}
    started = perf_counter()
    LOGGER.debug("Retrieving rules and schemas through MCP for %d cases", len(alerts))
    contexts = asyncio.run(retrieve_grounding(alerts, rules_path))
    LOGGER.debug("MCP retrieval took %.2f seconds", perf_counter() - started)
    context_text = json.dumps(contexts, sort_keys=True)
    dataset_key = sha256((case_hash + context_text).encode("utf-8")).hexdigest()

    trials: list[list[dict]] = []
    diagnostics: dict[str, dict] = {}
    has_grounded_case = any(
        (contexts[case["id"]]["requirement"] or {}).get("id") == case["expected"]["requirement_id"]
        for case in cases
    )
    model_client = open_model_client(settings) if has_grounded_case else nullcontext()
    with model_client as client:
        for trial in range(repeat):
            results = []
            for case in cases:
                result, details = _evaluate_case(client, case, contexts[case["id"]], settings, api, prompt)
                results.append(result)
                if trial == 0:
                    diagnostics[case["id"]] = details
            trials.append(results)
    report = {
        "model": settings.model, "api": api, "prompt": prompt, "dataset": dataset_key,
        "reproducibility": {
            "dataset_hash": fingerprint(alerts),
            "rule_version": fingerprint({key: context["requirement"] for key, context in contexts.items()}),
            "prompt_version": fingerprint({
                key: prompt_for_alert(context, alerts[key], prompt)
                for key, context in contexts.items() if context.get("requirement") and "response_schema" in context
            }),
            "model_config": model_metadata(settings),
        },
    }
    record_trials(report, trials)
    return report, diagnostics


def evaluation_exit_code(report: dict) -> int:
    results = all_results(report)
    if evaluation_status(results) != "complete":
        return 2
    return int(any(case["failures"] for case in results))
