"""Combine measurements from saved evaluation reports."""

import argparse
import json
from pathlib import Path

from llm_evaluation.metrics import aggregate_metrics
from llm_evaluation.runner import all_results


def read_metrics(path: Path) -> list[dict]:
    document = json.loads(path.read_text(encoding="utf-8"))
    report = document.get("model_evaluation", document) if isinstance(document, dict) else {}
    try:
        records = [case["metrics"] for case in all_results(report)]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path.name} has no per-case metrics.") from error
    return records


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m llm_evaluation aggregate", description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="Report files to combine")
    args = parser.parse_args(argv)
    try:
        metrics = [case for path in args.reports for case in read_metrics(path)]
        result = {"runs": len(args.reports), "metrics": aggregate_metrics(metrics)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0
