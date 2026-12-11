"""Retrieve rules through MCP, call the model, and grade its replies."""

import asyncio
import json
import logging
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from llm_evaluation.metrics import aggregate_metrics, case_metrics
from llm_evaluation.provider import open_model_client, triage_alert
from llm_evaluation.rag import retrieve_grounding
from llm_evaluation.settings import ModelSettings
from llm_evaluation.summary import compare_reply
from llm_evaluation.validator import review_response

LOGGER = logging.getLogger(__name__)


def run_evals(
    cases: list[dict], case_hash: str, settings: ModelSettings, api="chat", prompt="candidate", *, rules_path: Path,
) -> tuple[dict, dict[str, dict]]:
    """Grade each reply and collect the details used in the readable summary."""
    # The answer key stays in the runner. Retrieval and the model receive the alert.
    alerts = {case["id"]: case["alert"] for case in cases}
    started = perf_counter()
    LOGGER.debug("Retrieving rules and schemas through MCP for %d cases", len(alerts))
    contexts = asyncio.run(retrieve_grounding(alerts, rules_path))
    LOGGER.debug("MCP retrieval took %.2f seconds", perf_counter() - started)
    # Include the rules and schemas in the hash used to compare runs.
    context_text = json.dumps(contexts, sort_keys=True)
    case_hash = sha256((case_hash + context_text).encode("utf-8")).hexdigest()

    results = []
    diagnostics = {}
    with open_model_client(settings) as client:
        for case in cases:
            context = contexts[case["id"]]
            expected = case["expected"]["requirement_id"]
            found = (context["requirement"] or {}).get("id")
            retrieved = found == expected
            LOGGER.debug("Rule for case %r: expected=%r, retrieved=%r", case["id"], expected, found)
            usage: dict[str, int] = {}
            if not retrieved:
                failures = [f"retrieval: expected rule {expected!r}, got {found!r}"]
                results.append({
                    "id": case["id"], "raw_reply": "", "failures": failures, "status": "retrieval_error",
                    "metrics": case_metrics(case, None, failures, retrieved=False, latency=None,
                                            usage=usage, settings=settings, evaluated=False),
                })
                diagnostics[case["id"]] = {"model_seconds": 0.0, "comparison": compare_reply(case["expected"], None)}
                continue
            LOGGER.debug(
                "Sending case %r (%d rows) to model %r using %s and the %s prompt",
                case["id"], len(case["alert"]["rows"]), settings.model, api, prompt,
            )
            started = perf_counter()
            raw = triage_alert(
                client, model=settings.model, alert=case["alert"], api=api,
                prompt_name=prompt, context=context, usage=usage,
            )
            elapsed = perf_counter() - started
            LOGGER.debug("Received reply for case %r in %.2f seconds (%d characters)", case["id"], elapsed, len(raw))
            response, failures = review_response(raw, case, schema=context["response_schema"])
            LOGGER.debug("Case %r: %s (%d failed checks)", case["id"], "FAIL" if failures else "PASS", len(failures))
            results.append({
                "id": case["id"], "raw_reply": raw, "failures": failures,
                "metrics": case_metrics(case, response, failures, retrieved=True, latency=elapsed,
                                        usage=usage, settings=settings),
            })
            diagnostics[case["id"]] = {
                "model_seconds": round(elapsed, 3),
                "comparison": compare_reply(case["expected"], response),
            }
    report = {"model": settings.model, "api": api, "prompt": prompt, "dataset": case_hash, "cases": results}
    report["metrics"] = aggregate_metrics([case["metrics"] for case in results])
    return report, diagnostics


def evaluation_exit_code(report: dict) -> int:
    if any(case.get("status") == "retrieval_error" for case in report["cases"]):
        return 2
    return int(any(case["failures"] for case in report["cases"]))
