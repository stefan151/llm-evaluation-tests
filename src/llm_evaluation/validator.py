import json


from jsonschema import Draft202012Validator


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    """Catch duplicate JSON keys before the parser overwrites the earlier values."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def validate_response(raw: str, case: dict, *, schema: dict) -> list[str]:
    """Check the reply's format, then grade its severity and citations.

    An empty list means the reply passed every check.
    """
    try:
        response = json.loads(raw, object_pairs_hook=_unique_object)
    except ValueError as error:
        return [f"format: {error}"]

    errors = list(Draft202012Validator(schema).iter_errors(response))
    if errors:
        return [f"format: {error.message}" for error in errors]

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
    known_ids = {row["record_id"] for row in case["alert"]["rows"]}
    unknown_ids = cited_ids - known_ids
    if unknown_ids:
        failures.append(f"unknown record IDs: {sorted(unknown_ids)}")

    expected_ids = set(expected["evidence_ids"])
    if cited_ids != expected_ids:
        failures.append(f"evidence: expected {sorted(expected_ids)}, got {sorted(cited_ids)}")

    return failures
