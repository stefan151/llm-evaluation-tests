import json
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

from llm_data_quality_evals.public_data import scan_api_dataset


def load_cases(path: Path | None = None, dataset: str | None = None) -> tuple[list[dict], str]:
    if dataset:
        text = json.dumps(scan_api_dataset(dataset), sort_keys=True)
    elif path:
        text = path.read_text(encoding="utf-8")
    else:
        report = Path("reports/public/rag-cases.json")
        source = report if report.is_file() else files(__package__).joinpath("data", "alerts.json")
        text = source.read_text(encoding="utf-8")

    document = json.loads(text)
    cases = document.get("cases") if isinstance(document, dict) else document
    if not isinstance(cases, list) or not cases or not all(
        isinstance(case, dict)
        and isinstance(case.get("id"), str)
        and case["id"]
        and isinstance(case.get("alert"), dict)
        and isinstance(case.get("expected"), dict)
        for case in cases
    ):
        raise ValueError("Use a nonempty case list with id, alert, and expected for each entry.")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Each case needs a unique ID.")
    return cases, sha256(text.encode("utf-8")).hexdigest()
