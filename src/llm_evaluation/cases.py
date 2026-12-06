import json
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

DATASETS = ("bike_hourly", "beijing_pm25")


def load_cases(path: Path | None = None, dataset: str | None = None) -> tuple[list[dict], str]:
    source = path if path is not None else files(__package__).joinpath("data", "public_alerts.json")
    document = json.loads(source.read_text(encoding="utf-8"))
    cases = document.get("cases") if isinstance(document, dict) else document
    if not isinstance(cases, list) or not cases or not all(
        isinstance(case, dict)
        and isinstance(case.get("id"), str)
        and case["id"]
        and isinstance(case.get("alert"), dict)
        and isinstance(case.get("expected"), dict)
        and isinstance(case["expected"].get("requirement_id"), str)
        and case["expected"]["requirement_id"]
        and isinstance(case["expected"].get("severity"), str)
        and isinstance(case["expected"].get("evidence_ids"), list)
        and all(isinstance(record_id, str) for record_id in case["expected"]["evidence_ids"])
        for case in cases
    ):
        raise ValueError("Each case needs an ID, an alert, and expected severity, evidence IDs, and requirement ID.")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Each case needs a unique ID.")
    if dataset:
        cases = [case for case in cases if case["alert"].get("dataset") == dataset]
        if not cases:
            raise ValueError(f"No cases for {dataset!r}.")
    case_text = json.dumps(cases, sort_keys=True)
    return cases, sha256(case_text.encode("utf-8")).hexdigest()
