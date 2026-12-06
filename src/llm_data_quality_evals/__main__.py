"""Run labeled alerts against a model and score the replies."""

import argparse
import asyncio
import csv
import json
from hashlib import sha256
from pathlib import Path

from data_quality_checks.orders import write_report
from data_quality_checks.public_data import SOURCES
from openai import OpenAIError

from llm_alert_workflow.prompts import PROMPTS
from llm_alert_workflow.provider import open_model_client, triage_alert
from llm_alert_workflow.rag import retrieve_grounding
from llm_alert_workflow.settings import load_model_settings
from llm_data_quality_evals.cases import load_cases
from llm_data_quality_evals.grading import grade_response


def run_evals(cases, case_hash, settings, api="chat", prompt="candidate"):
    grounded = [case for case in cases if "requirement_id" in case["expected"]]
    contexts = {}
    if grounded:
        # Only the alert goes to retrieval and the model. The grader keeps the answer key.
        contexts = asyncio.run(retrieve_grounding({case["id"]: case["alert"] for case in grounded}))
        for case in grounded:
            expected = case["expected"]["requirement_id"]
            found = contexts[case["id"]]["requirement"]["id"]
            if found != expected:
                raise ValueError(f"Retrieval for {case['id']} expected {expected!r}, got {found!r}.")
        context_text = json.dumps(contexts, sort_keys=True)
        case_hash = sha256((case_hash + context_text).encode("utf-8")).hexdigest()

    results = []
    with open_model_client(settings) as client:
        for case in cases:
            context = contexts.get(case["id"])
            raw = triage_alert(
                client, model=settings.model, alert=case["alert"], api=api,
                prompt_name=prompt, context=context,
            )
            schema = context["response_schema"] if context else None
            failures = grade_response(raw, case, schema=schema)
            results.append({"id": case["id"], "raw_reply": raw, "failures": failures})
    return {"model": settings.model, "api": api, "prompt": prompt, "dataset": case_hash, "cases": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--cases", type=Path, help="Use a JSON case file or scan report")
    inputs.add_argument("--dataset", choices=SOURCES, help="Fetch and scan one UCI dataset")
    parser.add_argument("--case", help="Run one alert by ID")
    parser.add_argument("--api", choices=("chat", "responses"), default="chat")
    parser.add_argument("--prompt", choices=PROMPTS, default="candidate")
    parser.add_argument("--output", type=Path, help="Save a JSON report with the raw replies")
    args = parser.parse_args()

    try:
        settings = load_model_settings()
        cases, case_hash = load_cases(args.cases, args.dataset)
        if args.case:
            cases = [case for case in cases if case["id"] == args.case]
            if not cases:
                raise ValueError(f"No case with ID {args.case!r}.")
        report = run_evals(cases, case_hash, settings, args.api, args.prompt)
        if args.output:
            write_report(args.output, report)
    except (OSError, ValueError, csv.Error, RuntimeError, OpenAIError) as error:
        parser.error(str(error))

    passed = 0
    for case in report["cases"]:
        if case["failures"]:
            print(f"FAIL {case['id']} ({' | '.join(case['failures'])})")
        else:
            print(f"PASS {case['id']}")
            passed += 1
    print(f"{passed}/{len(cases)} passed.")
    return int(passed != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
