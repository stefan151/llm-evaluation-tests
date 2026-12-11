"""Explain the result of each check alongside the Python reference answer."""

from llm_evaluation.metrics import metric_summary

ROW_PREVIEW = 10


def _row_preview(ids: list[str]) -> dict:
    return {"count": len(ids), "examples": ids[:ROW_PREVIEW]}


def compare_reply(expected: dict, response: dict | None) -> dict:
    """Keep bounded row previews even when another field in the reply is invalid."""
    response = response or {}
    expected_ids = expected["evidence_ids"]
    cited_ids = response.get("evidence_ids")
    comparison = {
        "expected": {
            "severity": expected["severity"],
            "requirement_id": expected["requirement_id"],
            "rows": _row_preview(expected_ids),
        },
        "actual": {
            "severity": response.get("severity") if isinstance(response.get("severity"), str) else None,
            "requirement_id": response.get("requirement_id") if isinstance(response.get("requirement_id"), str) else None,
            "rows": None,
        },
    }
    if isinstance(cited_ids, list) and all(isinstance(row_id, str) for row_id in cited_ids):
        cited_ids = list(dict.fromkeys(cited_ids))
        cited_set, expected_set = set(cited_ids), set(expected_ids)
        comparison["actual"]["rows"] = _row_preview(cited_ids)
        comparison["missed_rows"] = _row_preview([row_id for row_id in expected_ids if row_id not in cited_set])
        comparison["extra_rows"] = _row_preview([row_id for row_id in cited_ids if row_id not in expected_set])
    return comparison


def _rows(preview: dict | None) -> str:
    if preview is None:
        return "unavailable"
    count = preview["count"]
    if count == 0:
        return "none"
    examples = ", ".join(repr(row_id)[1:-1] for row_id in preview["examples"])
    suffix = f" and {count - len(preview['examples'])} more" if count > len(preview["examples"]) else ""
    return f"{count} ({examples}{suffix})"


def _reference_lines(check: str, findings: dict) -> list[str]:
    if check == "duplicates":
        count = findings["group_count"]
        noun = "group" if count == 1 else "groups"
        lines = [f"  Python found {count} duplicate {noun}."]
        for group in findings["groups"][:3]:
            lines.append(f"    Matching rows {_rows(_row_preview(list(map(str, group))))}")
        return lines

    if check == "outliers" and findings["columns"]:
        columns = findings["columns"]
        names = sorted(columns, key=lambda name: -columns[name]["flagged_count"])
        lines = ["  Python's outlier bounds and flagged values"]
        for name in names[:8]:
            stats = columns[name]
            values = ", ".join(f"row {row['row_number']} = {row['value']}" for row in stats["rows"][:4])
            detail = f" ({values})" if values else ""
            lines.append(
                f"    {name!r} [{stats['lower_bound']}, {stats['upper_bound']}]"
                f" flagged {stats['flagged_count']}{detail}"
            )
        if len(names) > 8:
            lines.append(f"    See debug.log for the other {len(names) - 8} numeric columns.")
        return lines
    return []


def summarize_run(report: dict, diagnostics: dict[str, dict], findings: dict | None = None) -> str:
    """Show the outcome first, followed by a compact diagnosis for each failed check."""
    evaluation = report.get("model_evaluation", report)
    cases = evaluation["cases"]
    passed = sum(not case["failures"] for case in cases)
    lines = [f"Evaluation summary  |  {passed} of {len(cases)} checks passed"]
    if "rows_scanned" in report:
        lines.append(f"Dataset {report['dataset']!r}  |  {report['rows_scanned']} rows scanned")
        if report.get("input", {}).get("truncated"):
            lines.append("Input was truncated at the shared row limit. The grade covers that prefix.")
    if "model" in evaluation:
        lines.append(f"Model {evaluation['model']!r}  |  {evaluation['api']} API  |  {evaluation['prompt']} prompt")
    if evaluation.get("status", "complete") != "complete":
        lines.append(f"Evaluation status {evaluation['status']}. Check the case errors below or in report.json.")
    if "consistency" in evaluation:
        result = evaluation["consistency"]
        lines.append(
            f"First trial shown below. Across {result['trials']} trials, {result['stable_cases']} of "
            f"{result['comparable_cases']} comparable cases returned the same grade fields."
        )
    lines.extend(metric_summary(evaluation.get("metrics", {})))

    for case in cases:
        failures = case["failures"]
        check = case["id"]
        details = diagnostics[check]
        status = "FAIL" if failures else "PASS"
        lines.extend(["", f"{status}  {check}  |  model took {details['model_seconds']:.2f}s"])
        if "agent_checks" in case:
            calls = ", ".join(call["tool"] for call in case["tool_calls"]) or "none"
            lines.append(f"  Tool calls in order  {calls}")
            for name, value in case["agent_checks"].items():
                if value is not None:
                    lines.append(f"  {name.replace('_', ' ').capitalize()}  {value}")
        if not failures:
            continue
        if case.get("status", "completed") != "completed":
            lines.extend(f"  {error}" for error in failures)
            continue
        comparison = details["comparison"]
        expected, actual = comparison["expected"], comparison["actual"]
        for error in failures:
            if error.startswith("format: "):
                lines.append(f"  Reply format error — {error.removeprefix('format: ')[:240]}")
        lines.extend([
            f"  Python expected severity {expected['severity']!r}, rule {expected['requirement_id']!r}"
            f", affected rows {_rows(expected['rows'])}.",
            f"  Model returned severity {actual['severity']!r}, rule {actual['requirement_id']!r}"
            f", cited rows {_rows(actual['rows'])}.",
        ])
        for key, label in [("missed_rows", "Missing expected rows"), ("extra_rows", "Unexpected cited rows")]:
            if key in comparison and comparison[key]["count"]:
                lines.append(f"  {label} {_rows(comparison[key])}.")
        if findings and check in findings:
            lines.extend(_reference_lines(check, findings[check]))

    lines.extend(["", "See report.json for raw replies and debug.log for the full trace."])
    return "\n".join(lines)
