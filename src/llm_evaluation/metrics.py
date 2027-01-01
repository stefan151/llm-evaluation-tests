"""Count what the model got right, alongside the exact-match grade."""

from decimal import Decimal
from statistics import mean

from llm_evaluation.settings import ModelSettings


def evidence_scores(tp: int, fp: int, fn: int, unknown: int) -> dict:
    """Both empty sets earn 1. A one-sided empty set earns 0."""
    empty = tp == fp == fn == 0
    precision = tp / (tp + fp) if tp + fp else float(empty)
    recall = tp / (tp + fn) if tp + fn else float(empty)
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "hallucinated_ids": unknown,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "hallucinated_evidence_rate": unknown / (tp + fp) if tp + fp else 0.0,
    }


def case_metrics(
    case: dict, response: dict | None, failures: list[str], *, retrieved: bool,
    latency: float | None, usage: dict[str, int], settings: ModelSettings, evaluated: bool = True,
) -> dict:
    predicted = (response or {}).get("evidence_ids")
    predicted_ids = set(predicted) if isinstance(predicted, list) and all(isinstance(i, str) for i in predicted) else set()
    expected = case["expected"]
    expected_ids = set(expected["evidence_ids"])
    known = {row[0] if isinstance(row, list) else row["record_id"] for row in case["alert"]["rows"]}
    cost = None
    if usage and settings.input_price is not None and settings.output_price is not None:
        cost = (
            settings.input_price * usage["input_tokens"] + settings.output_price * usage["output_tokens"]
        ) / 1_000_000
    return {
        "evidence": evidence_scores(
            len(expected_ids & predicted_ids), len(predicted_ids - expected_ids),
            len(expected_ids - predicted_ids), len(predicted_ids - known),
        ) if evaluated else None,
        "schema_compliant": not any(f.startswith("format: ") for f in failures) if evaluated else None,
        "requirement_retrieved": retrieved,
        "severity_correct": (response or {}).get("severity") == expected["severity"] if evaluated else None,
        "latency_seconds": round(latency, 6) if latency is not None else None,
        "tokens": usage or None,
        "estimated_cost_usd": str(cost) if cost is not None else None,
    }


def aggregate_metrics(cases: list[dict]) -> dict:
    """Add counts before calculating rates, so large and small cases combine correctly."""
    evidence = [case["evidence"] for case in cases if case["evidence"] is not None]
    latencies = [case["latency_seconds"] for case in cases if case["latency_seconds"] is not None]
    usage = [case["tokens"] for case in cases if case["tokens"] is not None]
    costs = [Decimal(case["estimated_cost_usd"]) for case in cases if case["estimated_cost_usd"] is not None]
    counts = ("true_positives", "false_positives", "false_negatives", "hallucinated_ids")
    result = {
        "cases": len(cases),
        "evaluated_cases": len(evidence),
        "evidence": evidence_scores(*(sum(row[key] for row in evidence) for key in counts)) if evidence else None,
        "latency": {"measured_cases": len(latencies), "mean_seconds": round(mean(latencies), 6) if latencies else None},
        "tokens": {
            "measured_cases": len(usage),
            "input_tokens": sum(row["input_tokens"] for row in usage) if usage else None,
            "output_tokens": sum(row["output_tokens"] for row in usage) if usage else None,
        },
        "cost": {"priced_cases": len(costs), "estimated_usd": str(sum(costs)) if costs else None},
    }
    for name, key in (
        ("json_schema_compliance", "schema_compliant"),
        ("requirement_retrieval_accuracy", "requirement_retrieved"),
        ("severity_accuracy", "severity_correct"),
    ):
        scores = [case[key] for case in cases if case[key] is not None]
        result[name] = {"correct": sum(scores), "total": len(scores), "rate": mean(scores) if scores else None}
    return result


def metric_summary(metrics: dict) -> list[str]:
    if not metrics:
        return []
    lines = []
    evidence = metrics["evidence"]
    if evidence is not None:
        lines.append(
            f"Evidence precision {evidence['precision']:.1%}  |  recall {evidence['recall']:.1%}"
            f"  |  F1 {evidence['f1']:.1%}  |  hallucinated {evidence['hallucinated_evidence_rate']:.1%}"
        )
        lines.append(f"Evidence false positives {evidence['false_positives']}  |  false negatives {evidence['false_negatives']}")
    lines.append("  |  ".join(
        f"{label} {metrics[key]['correct']}/{metrics[key]['total']}"
        for label, key in (
            ("Schema", "json_schema_compliance"), ("Rule retrieval", "requirement_retrieval_accuracy"),
            ("Severity", "severity_accuracy"),
        )
    ))
    latency = metrics["latency"]["mean_seconds"]
    tokens = metrics["tokens"]
    cost = metrics["cost"]
    if latency is not None:
        lines.append(f"Mean model time {latency:.2f}s")
    if tokens["measured_cases"]:
        lines.append(f"Provider tokens {tokens['input_tokens']} in / {tokens['output_tokens']} out")
    if cost["priced_cases"]:
        lines.append(f"Estimated cost USD {cost['estimated_usd']} across {cost['priced_cases']} priced cases")
    return lines
