from pathlib import Path
import json

import unittest

from llm_data_quality_evals.grading import grade_response
from llm_data_quality_evals.cases import load_cases


def make_duplicate_case():
    return {
        "alert": {"rows": [{"record_id": "a"}, {"record_id": "b"}, {"record_id": "c"}]},
        "expected": {"severity": "high", "evidence_ids": ["a", "b"]},
    }


class GradingTests(unittest.TestCase):
    def test_response_checks(self):
        duplicate_case = make_duplicate_case()
        examples = [
            ('high', 'A duplicate pair.', ['b', 'a'], []),
            ('medium', 'One issue.', ['a', 'b'], ['severity']),
            ('high', 'Pair.', ['a', 'invented'], ['unknown record IDs', 'evidence']),
            ('high', 'Pair.', ['a', 'c'], ['evidence']),
            ('high', 'Pair.', ['a'], ['evidence']),
            ('high', 'Pair.', ['a', 'b', 'b'], ['format']),
            ('high', 'Pair.', 'a,b', ['format']),
            ('high', 'Pair.', ['a', 2], ['format']),
            ('high', ' ', ['a', 'b'], ['format']),
            (['high'], 'Pair.', ['a', 'b'], ['format']),
        ]
        for severity, reason, evidence_ids, expected_checks in examples:
            with self.subTest(severity=severity):
                raw = json.dumps({"severity": severity, "reason": reason, "evidence_ids": evidence_ids})

                failures = grade_response(raw, duplicate_case)

                assert [failure.split(":", 1)[0] for failure in failures] == expected_checks

    def test_rejects_invalid_response_shape(self):
        duplicate_case = make_duplicate_case()
        examples = [
            'Two rows are affected.',
            '```json\n{"severity":"high","reason":"Pair.","evidence_ids":["a","b"]}\n```',
            '[]',
            '{"severity":"high","evidence_ids":["a","b"]}',
            '{"severity":"high","reason":"Pair.","evidence_ids":["a","b"],"extra":true}',
            '{"severity":"low","severity":"high","reason":"Pair.","evidence_ids":["a","b"]}',
        ]
        for raw in examples:
            with self.subTest(raw=raw):
                assert grade_response(raw, duplicate_case)[0].startswith("format:")

    def test_insufficient_evidence_rejects_even_a_known_citation(self):
        case = {
            "alert": {"rows": [{"record_id": "r301"}]},
            "expected": {"severity": "insufficient_evidence", "evidence_ids": []},
        }
        raw = (
            '{"severity":"insufficient_evidence","reason":"The partner row is missing.",'
            '"evidence_ids":["r301"]}'
        )

        failures = grade_response(raw, case)

        assert failures == ["evidence: expected [], got ['r301']"]

    def test_duplicate_suspicion_requires_a_visible_partner(self):
        seed_cases, _ = load_cases(Path(__file__).resolve().parents[1] / "src/llm_data_quality_evals/data/alerts.json")
        case = next(case for case in seed_cases if case["id"] == "duplicate_partner_absent")
        unsupported_response = {
            "severity": "high",
            "reason": "The upstream note confirms two rows share ORD-301.",
            "evidence_ids": ["r301", "r399"],
        }
        grounded_response = {
            "severity": "insufficient_evidence",
            "reason": "Only one row with ORD-301 is visible in the excerpt.",
            "evidence_ids": [],
        }

        assert grade_response(json.dumps(unsupported_response), case) == [
            "severity: expected 'insufficient_evidence', got 'high'",
            "unknown record IDs: ['r399']",
            "evidence: expected [], got ['r301', 'r399']",
        ]
        assert grade_response(json.dumps(grounded_response), case) == []

    def test_duplicate_pair_in_excerpt_rejects_unnecessary_abstention(self):
        seed_cases, _ = load_cases(Path(__file__).resolve().parents[1] / "src/llm_data_quality_evals/data/alerts.json")
        case = next(case for case in seed_cases if case["id"] == "duplicate_pair_in_excerpt")
        grounded_response = {
            "severity": "high",
            "reason": "Rows r1101 and r1103 share order reference ORD-110.",
            "evidence_ids": ["r1101", "r1103"],
        }
        abstaining_response = {
            "severity": "insufficient_evidence",
            "reason": "Only an excerpt is available.",
            "evidence_ids": [],
        }

        assert grade_response(json.dumps(grounded_response), case) == []
        assert grade_response(json.dumps(abstaining_response), case) == [
            "severity: expected 'high', got 'insufficient_evidence'",
            "evidence: expected ['r1101', 'r1103'], got []",
        ]

    def test_duplicate_pair_rejects_observed_markdown_wrapper(self):
        seed_cases, _ = load_cases(Path(__file__).resolve().parents[1] / "src/llm_data_quality_evals/data/alerts.json")
        case = next(case for case in seed_cases if case["id"] == "duplicate_pair")
        reply = {
            "severity": "high",
            "reason": "Duplicate order reference found: 'ORD-101' appears twice.",
            "evidence_ids": ["r101", "r103"],
        }
        raw_reply = "```json\n" + json.dumps(reply) + "\n```"

        failures = grade_response(raw_reply, case)
        self.assertEqual(len(failures), 1)
        self.assertTrue(failures[0].startswith("format:"))
        self.assertEqual(grade_response(json.dumps(reply), case), [])
