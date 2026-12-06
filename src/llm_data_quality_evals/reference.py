def label_case(case_id: str, alert: dict, affected_ids: list[str]) -> dict:
    """Build the answer key using the rows the model will actually see."""
    visible_ids = {row["record_id"] for row in alert["rows"]}
    evidence = [record_id for record_id in affected_ids if record_id in visible_ids]
    if len(evidence) >= 2:
        severity = "high"
    elif alert["scope"] == "excerpt":
        severity = "insufficient_evidence"
    else:
        severity = "medium" if evidence else "low"

    return {
        "id": case_id,
        "alert": alert,
        "expected": {
            "severity": severity,
            "evidence_ids": evidence if severity in {"high", "medium"} else [],
        },
    }
