import json
from decimal import Decimal

import pytest
from eval_examples import inventory_example

from llm_evaluation.aggregate import main
from llm_evaluation.metrics import aggregate_metrics, case_metrics, evidence_scores
from llm_evaluation.settings import ModelSettings


@pytest.mark.parametrize(
    "counts, wanted",
    [
        ((0, 0, 0, 0), (1, 1, 1, 0)),
        ((0, 0, 2, 0), (0, 0, 0, 0)),
        ((0, 2, 0, 1), (0, 0, 0, 0.5)),
        ((2, 1, 2, 1), (2 / 3, 0.5, 4 / 7, 1 / 3)),
    ],
)
def test_evidence_scores(counts, wanted):
    scores = evidence_scores(*counts)
    assert tuple(scores[key] for key in ("precision", "recall", "f1", "hallucinated_evidence_rate")) == pytest.approx(wanted)


def test_case_metrics_are_independent_of_exact_match_and_cost_needs_a_price():
    case, _ = inventory_example()
    predicted = [case["expected"]["evidence_ids"][0], "unseen"]
    response = {"severity": "low", "evidence_ids": predicted}
    settings = ModelSettings("https://example.invalid", "test", "test-key", Decimal("2"), Decimal("5"))
    result = case_metrics(
        case, response, ["format: missing rule"], retrieved=True, latency=0.125,
        usage={"input_tokens": 1000, "output_tokens": 500}, settings=settings,
    )
    assert result["evidence"] == evidence_scores(1, 1, 1, 1)
    assert result["schema_compliant"] is False
    assert result["requirement_retrieved"] is True
    assert result["severity_correct"] is False
    assert result["estimated_cost_usd"] == "0.0045"
    assert result["latency_seconds"] == 0.125


def test_aggregation_uses_counts_and_excludes_cases_skipped_before_model_call(tmp_path, capsys):
    case, _ = inventory_example()
    settings = ModelSettings("https://example.invalid", "test", "test-key")
    good = case_metrics(case, case["expected"], [], retrieved=True, latency=0.2, usage={}, settings=settings)
    invalid = case_metrics(case, None, ["format: invalid JSON"], retrieved=True, latency=0.4, usage={}, settings=settings)
    skipped = case_metrics(case, None, ["retrieval: no rule"], retrieved=False, latency=None,
                           usage={}, settings=settings, evaluated=False)
    answer = aggregate_metrics([good, invalid, skipped])
    assert answer["evaluated_cases"] == 2
    assert answer["evidence"] == evidence_scores(2, 0, 2, 0)
    assert answer["requirement_retrieval_accuracy"] == {"correct": 2, "total": 3, "rate": 2 / 3}
    assert answer["json_schema_compliance"]["rate"] == 0.5
    assert answer["severity_accuracy"]["rate"] == 0.5
    assert answer["latency"]["mean_seconds"] == 0.3
    assert answer["cost"]["estimated_usd"] is None
    assert answer["tokens"]["output_tokens"] is None
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps({"model_evaluation": {"cases": [{"metrics": good}]}}), encoding="utf-8")
    second.write_text(json.dumps({"cases": [{"metrics": invalid}, {"metrics": skipped}]}), encoding="utf-8")
    assert main([str(first), str(second)]) == 0
    assert json.loads(capsys.readouterr().out) == {"runs": 2, "metrics": answer}


def test_no_measured_cases_have_unavailable_rates():
    answer = aggregate_metrics([])
    assert answer["evidence"] is None
    assert answer["requirement_retrieval_accuracy"]["rate"] is None
    assert answer["latency"]["mean_seconds"] is None
