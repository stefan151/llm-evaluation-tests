import json


SEVERITIES = {"high", "medium", "low", "insufficient_evidence"}
RESPONSE_KEYS = {"severity", "reason", "evidence_ids"}


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def validate_response(raw: str, case: dict, *, schema: dict | None = None) -> list[str]:
    """Return all failed checks that can be evaluated for this response."""
    try:
        response = json.loads(raw, object_pairs_hook=_unique_object)
    except ValueError as error:
        return [f"format: {error}"]

    expected = case["expected"]
    expected_keys = RESPONSE_KEYS
    shape_error = "format: expected a JSON object with severity, reason, and evidence_ids"
    if "requirement_id" in expected:
        expected_keys = RESPONSE_KEYS | {"requirement_id"}
        shape_error = "format: expected a JSON object with severity, reason, evidence_ids, and requirement_id"
    if not isinstance(response, dict) or set(response) != expected_keys:
        return [shape_error]

    if schema is not None:
        from jsonschema import Draft202012Validator

        errors = list(Draft202012Validator(schema).iter_errors(response))
        if errors:
            return [f"format: {error.message}" for error in errors]

    failures = []
    if "requirement_id" in expected and response["requirement_id"] != expected["requirement_id"]:
        failures.append(
            f"requirement citation: expected {expected['requirement_id']!r}, "
            f"got {response['requirement_id']!r}"
        )

    severity = response["severity"]
    if not isinstance(severity, str) or severity not in SEVERITIES:
        failures.append(f"format: invalid severity {severity!r}")
    elif severity != expected["severity"]:
        failures.append(f"severity: expected {expected['severity']!r}, got {severity!r}")

    reason = response["reason"]
    if not isinstance(reason, str) or not reason.strip():
        failures.append("format: reason must be a non-empty string")

    evidence_ids = response["evidence_ids"]
    if not isinstance(evidence_ids, list) or not all(
        isinstance(record_id, str) for record_id in evidence_ids
    ):
        failures.append("format: evidence_ids must be a list of strings")
        return failures

    cited_ids = set(evidence_ids)
    if len(cited_ids) != len(evidence_ids):
        failures.append("format: evidence_ids must be unique")

    known_ids = {row["record_id"] for row in case["alert"]["rows"]}
    unknown_ids = cited_ids - known_ids
    if unknown_ids:
        failures.append(f"unknown record IDs: {sorted(unknown_ids)}")

    expected_ids = set(expected["evidence_ids"])
    if cited_ids != expected_ids:
        failures.append(f"evidence: expected {sorted(expected_ids)}, got {sorted(cited_ids)}")

    return failures
