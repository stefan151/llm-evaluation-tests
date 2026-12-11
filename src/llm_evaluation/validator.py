import json
import logging


from jsonschema import Draft202012Validator

LOGGER = logging.getLogger(__name__)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    """Catch duplicate JSON keys before the parser overwrites the earlier values."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    raise ValueError(f"{token} is not valid JSON")


def parse_json(raw: str):
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def validate_response(raw: str, case: dict, *, schema: dict) -> list[str]:
    """Check the reply's format, then grade its severity and citations.

    An empty list means the reply passed every check.
    """
    _, failures = review_response(raw, case, schema=schema)
    return failures


def review_response(raw: str, case: dict, *, schema: dict) -> tuple[dict | None, list[str]]:
    """Keep readable reply fields available for diagnostics if the schema check fails."""
    try:
        response = parse_json(raw)
    except ValueError as error:
        LOGGER.debug("Could not parse the reply for case %r as JSON: %s", case.get("id"), error)
        return None, [f"format: {error}"]

    errors = list(Draft202012Validator(schema).iter_errors(response))
    if errors:
        for issue in errors:
            LOGGER.debug("Reply format error for case %r: %.240s", case.get("id"), issue.message)
        return response if isinstance(response, dict) else None, [f"format: {error.message}" for error in errors]

    expected = case["expected"]
    failures = []
    if response["requirement_id"] != expected["requirement_id"]:
        failures.append(
            f"requirement citation: expected {expected['requirement_id']!r}, "
            f"got {response['requirement_id']!r}"
        )
    if response["severity"] != expected["severity"]:
        failures.append(f"severity: expected {expected['severity']!r}, got {response['severity']!r}")

    # Citation order is irrelevant. The cited IDs must match the expected set.
    cited_ids = set(response["evidence_ids"])
    known_ids = {row[0] if isinstance(row, list) else row["record_id"] for row in case["alert"]["rows"]}
    unknown_ids = cited_ids - known_ids
    if unknown_ids:
        failures.append(f"unknown record IDs: {sorted(unknown_ids)}")

    expected_ids = set(expected["evidence_ids"])
    if LOGGER.isEnabledFor(logging.DEBUG):
        LOGGER.debug(
            "Parsed reply for case %r: severity expected=%r got=%r, "
            "rule expected=%r got=%r, evidence expected=%r got=%r",
            case.get("id"), expected["severity"], response["severity"],
            expected["requirement_id"], response["requirement_id"],
            sorted(expected_ids), sorted(cited_ids),
        )
    if cited_ids != expected_ids:
        failures.append(f"evidence: expected {sorted(expected_ids)}, got {sorted(cited_ids)}")

    return response, failures
