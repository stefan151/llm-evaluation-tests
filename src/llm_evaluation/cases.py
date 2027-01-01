import json
from hashlib import sha256
from pathlib import Path


def load_cases(path: Path, dataset: str | None = None) -> tuple[list[dict], str]:
    """Read labeled alerts and return the selected cases with a hash for the run.

    Each case carries the alert and the answer key the runner uses for grading.
    Pass a dataset name to keep just that dataset's cases.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    cases = document.get("cases") if isinstance(document, dict) else document
    # Check the case fields here. The runner validates each alert against its schema later.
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
    return cases, hash_cases(cases)


def hash_cases(cases: list[dict]) -> str:
    """Fingerprint the cases independently of their JSON field order."""
    return fingerprint(cases)


def fingerprint(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()
