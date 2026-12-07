"""Compare two runs on the same alerts."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Report:
    model: str
    api: str
    prompt: str
    dataset: str
    cases: dict[str, bool]


def read_report(path: Path) -> Report:
    """Read a completed run and keep the pass or fail result for each case."""
    data = json.loads(path.read_text(encoding="utf-8"))
    fields = ("model", "api", "prompt", "dataset")
    if not isinstance(data, dict) or not all(isinstance(data.get(field), str) and data[field] for field in fields):
        raise ValueError(f"{path} is missing live eval metadata")
    records = data.get("cases")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} contains no live eval cases")

    cases = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError(f"{path} contains a case without an ID")
        case_id = record["id"]
        if case_id in cases:
            raise ValueError(f"{path} contains repeated results for {case_id!r}")
        if not isinstance(record.get("raw_reply"), str) or not isinstance(record.get("failures"), list):
            raise ValueError(f"{path} has no completed model reply for {case_id!r}")
        cases[case_id] = not record["failures"]
    return Report(data["model"], data["api"], data["prompt"], data["dataset"], cases)


def summarize(baseline: Report, candidate: Report) -> str:
    """Compare two runs on the same inputs and show which cases changed."""
    if (baseline.prompt, candidate.prompt) != ("baseline", "candidate"):
        raise ValueError("Pass the baseline report first and the candidate report second")
    if (baseline.api, baseline.model) != (candidate.api, candidate.model):
        raise ValueError("Both runs must use the same API and model")
    if baseline.dataset != candidate.dataset or baseline.cases.keys() != candidate.cases.keys():
        raise ValueError("Both runs must use the same dataset and selected cases")

    baseline_passes = {case_id for case_id, passed in baseline.cases.items() if passed}
    candidate_passes = {case_id for case_id, passed in candidate.cases.items() if passed}
    fixed = ", ".join(sorted(candidate_passes - baseline_passes)) or "none"
    regressed = ", ".join(sorted(baseline_passes - candidate_passes)) or "none"
    failed_both = ", ".join(sorted(baseline.cases.keys() - (baseline_passes | candidate_passes)))
    total = len(baseline.cases)
    return "\n".join([
        f"Model: {baseline.model} ({baseline.api})",
        f"Baseline: {len(baseline_passes)}/{total} passed",
        f"Candidate: {len(candidate_passes)}/{total} passed",
        f"Fixed: {fixed}",
        f"Regressed: {regressed}",
        f"Failed in both: {failed_both or 'none'}",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Baseline JSON report")
    parser.add_argument("candidate", type=Path, help="Candidate JSON report")
    args = parser.parse_args()
    try:
        comparison = summarize(read_report(args.baseline), read_report(args.candidate))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(comparison)


if __name__ == "__main__":
    main()
