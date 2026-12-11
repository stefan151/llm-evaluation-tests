"""Run labeled alerts against a model and score the replies."""

import argparse
import json
import logging
import sys
from pathlib import Path

from jsonschema import ValidationError
from openai import OpenAIError

from llm_evaluation.cases import load_cases
from llm_evaluation.reporting import DEFAULT_REPORT_DIR, report_run, write_report
from llm_evaluation.requirements import load_requirements
from llm_evaluation.runner import evaluation_exit_code, run_evals
from llm_evaluation.settings import load_model_settings
from llm_evaluation.summary import summarize_run

LOGGER = logging.getLogger("llm_evaluation.cli")


def main(argv: list[str] | None = None) -> int:
    """Run a table scan or evaluate the model on labeled alerts."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["scan"]:
        from llm_evaluation.scan import main as scan_main

        return scan_main(argv[1:])
    if argv[:1] == ["aggregate"]:
        from llm_evaluation.aggregate import main as aggregate_main

        return aggregate_main(argv[1:])
    if argv[:1] == ["agent"]:
        from llm_evaluation.agent import main as agent_main

        return agent_main(argv[1:])

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="See scan --help for table checks, agent --help for tool tasks, or aggregate --help for run metrics.",
    )
    parser.add_argument("--cases", type=Path, required=True, help="Read labeled alerts from JSON")
    parser.add_argument("--rules", type=Path, required=True, help="Read the rule catalog from JSON")
    parser.add_argument("--dataset", help="Filter the supplied cases by dataset name")
    parser.add_argument("--case", help="Run one alert by ID")
    parser.add_argument("--api", choices=("chat", "responses"), default="chat")
    parser.add_argument("--prompt", choices=("baseline", "candidate"), default="candidate")
    parser.add_argument("--repeat", type=int, default=1, help="Run the same cases again to measure consistency")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR, help="Save run files under this folder (default: %(default)s)")
    parser.add_argument("--output", type=Path, help="Also save the JSON report to this path")
    parser.add_argument("--debug", action="store_true", help="Show rule lookup, parsing, and grading on stderr")
    args = parser.parse_args(argv)

    try:
        with report_run("eval", args.report_dir, args.debug) as run_dir:
            cases, case_hash = load_cases(args.cases, args.dataset)
            LOGGER.debug("Loaded labeled cases from %r (count=%d)", args.cases.name, len(cases))
            rules = load_requirements(args.rules)
            LOGGER.debug("Loaded rules from %r (count=%d)", args.rules.name, len(rules))
            if args.case:
                cases = [case for case in cases if case["id"] == args.case]
                if not cases:
                    raise ValueError(f"No case with ID {args.case!r}.")
            settings = load_model_settings()
            report, diagnostics = run_evals(
                cases, case_hash, settings, args.api, args.prompt, rules_path=args.rules, repeat=args.repeat,
            )
            passed = sum(not case["failures"] for case in report["cases"])
            report_json = json.dumps(report, indent=2, ensure_ascii=False)
            write_report(run_dir / "report.json", report_json)
            if args.output:
                write_report(args.output, report_json)
            write_report(run_dir / "summary.txt", summarize_run(report, diagnostics))
            LOGGER.info("Graded %d cases, %d passed", len(report["cases"]), passed)
    except ValidationError as error:
        parser.error(error.message)
    except (OSError, ValueError, RuntimeError, OpenAIError) as error:
        parser.error(str(error))

    for case in report["cases"]:
        if case["failures"]:
            print(f"FAIL {case['id']} ({' | '.join(case['failures'])})")
        else:
            print(f"PASS {case['id']}")
    print(f"{passed}/{len(cases)} passed.")
    return evaluation_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
