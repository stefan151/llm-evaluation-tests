"""Run labeled alerts against a model and score the replies."""

import argparse
import asyncio
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from jsonschema import ValidationError
from openai import OpenAIError

from llm_evaluation.cases import DATASETS, load_cases
from llm_evaluation.provider import open_model_client, triage_alert
from llm_evaluation.rag import retrieve_grounding
from llm_evaluation.settings import load_model_settings
from llm_evaluation.validator import validate_response


def run_evals(cases, case_hash, settings, api="chat", prompt="candidate"):
    # The answer key stays in the runner. Retrieval and the model receive the alert.
    contexts = asyncio.run(retrieve_grounding({case["id"]: case["alert"] for case in cases}))
    for case in cases:
        expected = case["expected"]["requirement_id"]
        found = contexts[case["id"]]["requirement"]["id"]
        if found != expected:
            raise ValueError(f"Retrieval for {case['id']} expected {expected!r}, got {found!r}.")
    context_text = json.dumps(contexts, sort_keys=True)
    case_hash = sha256((case_hash + context_text).encode("utf-8")).hexdigest()

    results = []
    with open_model_client(settings) as client:
        for case in cases:
            context = contexts[case["id"]]
            raw = triage_alert(
                client, model=settings.model, alert=case["alert"], api=api,
                prompt_name=prompt, context=context,
            )
            failures = validate_response(raw, case, schema=context["response_schema"])
            results.append({"id": case["id"], "raw_reply": raw, "failures": failures})
    return {"model": settings.model, "api": api, "prompt": prompt, "dataset": case_hash, "cases": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--cases", type=Path, help="Use a labeled JSON case file")
    inputs.add_argument("--dataset", choices=DATASETS, help="Run bundled alerts from one public dataset")
    parser.add_argument("--case", help="Run one alert by ID")
    parser.add_argument("--api", choices=("chat", "responses"), default="chat")
    parser.add_argument("--prompt", choices=("baseline", "candidate"), default="candidate")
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
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.output.parent) as directory:
                temporary_report = Path(directory) / args.output.name
                temporary_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                temporary_report.replace(args.output)
    except ValidationError as error:
        parser.error(error.message)
    except (OSError, ValueError, RuntimeError, OpenAIError) as error:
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
