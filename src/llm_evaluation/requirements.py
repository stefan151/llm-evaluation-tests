"""Retrieve runtime requirements and packaged API contracts."""

import json
import re
from importlib.resources import files
from pathlib import Path

ALERT_CONTRACT = "contracts://quality/alert/v1"
TRIAGE_CONTRACT = "contracts://quality/triage/v1"
CONTRACT_FILES = {
    ALERT_CONTRACT: "alert.v1.schema.json",
    TRIAGE_CONTRACT: "triage.v1.schema.json",
}


def _load(name: str):
    package_file = files("llm_evaluation").joinpath("schemas").joinpath(name)
    return json.loads(package_file.read_text(encoding="utf-8"))


def read_contract(uri: str) -> dict:
    return _load(CONTRACT_FILES[uri])


def load_requirements(path: Path) -> list[dict]:
    """Read the rules supplied for this run and check that each can be cited.

    A rule without a dataset applies to any dataset.
    """
    catalog = json.loads(path.read_text(encoding="utf-8"))
    required = ("id", "check", "field", "title", "text")
    optional = ("dataset", "source")
    if not isinstance(catalog, list) or not catalog or not all(
        isinstance(rule, dict)
        and all(isinstance(rule.get(key), str) and rule[key].strip() for key in required)
        and all(key not in rule or (isinstance(rule[key], str) and rule[key].strip()) for key in optional)
        for rule in catalog
    ):
        raise ValueError("Rules must be a JSON array with an ID, check, field, title, and text for each rule.")
    if len({rule["id"] for rule in catalog}) != len(catalog):
        raise ValueError("Each rule needs a unique ID.")
    return catalog


def _words(value: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", value.casefold()))


def search_requirements(
    catalog: list[dict], dataset: str, query: str, limit: int = 2, *, check: str | None = None, field: str | None = None,
) -> list[dict]:
    """Prefer an exact check and field, then rank other matches by keywords."""
    if not 1 <= limit <= 5:
        raise ValueError("limit must be between 1 and 5.")

    query_words = _words(query)
    matches = []
    for item in catalog:
        rule_dataset = item.get("dataset")
        if rule_dataset is not None and rule_dataset != dataset:
            continue
        topic = _words(f"{item['check']} {item['field']}")
        searchable = _words(f"{item['title']} {item['text']}")
        # A match on the check or field counts more than a match in the description.
        score = 3 * len(query_words & topic) + len(query_words & searchable)
        exact_match = item["check"] == check and item["field"] == field
        if score or exact_match:
            matches.append((exact_match, score, rule_dataset == dataset, item))
    matches.sort(key=lambda match: (not match[0], -match[1], not match[2], match[3]["id"]))
    return [{**item, "score": score} for _, score, _, item in matches[:limit]]
