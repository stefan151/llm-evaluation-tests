"""Dataset-scoped retrieval over packaged requirements and API contracts."""

import json
import re
from importlib.resources import files


ALERT_CONTRACT = "contracts://quality/alert/v1"
TRIAGE_CONTRACT = "contracts://quality/triage/v1"
CONTRACT_FILES = {
    ALERT_CONTRACT: "alert.v1.schema.json",
    TRIAGE_CONTRACT: "triage.v1.schema.json",
}


def _load(name: str):
    package_file = files("llm_alert_workflow").joinpath("knowledge").joinpath(name)
    return json.loads(package_file.read_text(encoding="utf-8"))


def read_contract(uri: str) -> dict:
    return _load(CONTRACT_FILES[uri])


def requirements_for(dataset: str) -> list[dict]:
    requirements = [
        item for item in _load("requirements.v1.json") if item["dataset"] == dataset
    ]
    if not requirements:
        raise ValueError(f"Unknown dataset {dataset!r}.")
    return requirements


def _words(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def search_requirements(dataset: str, query: str, limit: int = 2) -> list[dict]:
    """Rank keyword overlap within one dataset. Omit results with no matching words."""
    if not 1 <= limit <= 5:
        raise ValueError("limit must be between 1 and 5.")

    query_words = _words(query)
    matches = []
    for item in requirements_for(dataset):
        topic = _words(f"{item['check']} {item['field']}")
        searchable = _words(f"{item['title']} {item['text']}")
        score = 3 * len(query_words & topic) + len(query_words & searchable)
        if score:
            matches.append((score, item))
    matches.sort(key=lambda match: (-match[0], match[1]["id"]))
    return [{**item, "score": score} for score, item in matches[:limit]]
