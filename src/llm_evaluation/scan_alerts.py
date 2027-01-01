"""Pair raw dataset inputs with local answer keys."""

from llm_evaluation.quality import Row


def build_scan_cases(
    dataset: str, columns: list[str], rows: list[Row], findings: dict, rules: dict,
    *, batch_rows: int | None = None, offset: int = 0,
) -> list[dict]:
    """Use the same table, in source order, for each selected model check."""
    table = [[str(position), *row] for position, row in enumerate(rows, offset + 1)]
    cases = []
    for layer, result in findings.items():
        rule = rules[layer]
        if layer == "profile":
            if batch_rows is not None and batch_rows < len(rows):
                for start in range(0, len(rows), batch_rows):
                    batch = rows[start:start + batch_rows]
                    case, = build_scan_cases(dataset, columns, batch, {"profile": result}, rules, offset=start)
                    case["id"] = f"profile-{start + 1}-{start + len(batch)}"
                    cases.append(case)
                continue
            affected = {position for position, row in enumerate(rows, offset + 1) if None in row}
        elif layer == "duplicates":
            affected = {position for group in result["groups"] for position in group}
        else:
            affected = {entry["row_number"] for column in result["columns"].values() for entry in column["rows"]}

        severity = ("low", "medium", "high")[min(len(affected), 2)]
        if layer == "outliers" and not result["columns"]:
            severity = "insufficient_evidence"
        cases.append({
            "id": layer,
            "alert": {
                "dataset": dataset, "check": rule["check"], "field": rule["field"], "scope": "complete",
                "columns": columns, "rows": table,
            },
            "expected": {
                "severity": severity,
                "evidence_ids": [str(position) for position in sorted(affected)],
                "requirement_id": rule["id"],
            },
        })
    return cases
