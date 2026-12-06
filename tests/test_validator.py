import json

import unittest

from llm_evaluation.validator import validate_response
from llm_evaluation.requirements import TRIAGE_CONTRACT, read_contract


SCHEMA = read_contract(TRIAGE_CONTRACT)


def make_duplicate_case():
    return {
        "alert": {"rows": [{"record_id": "a"}, {"record_id": "b"}, {"record_id": "c"}]},
        "expected": {"severity": "high", "evidence_ids": ["a", "b"], "requirement_id": "AIR-HOUR-001"},
    }


class ValidatorTests(unittest.TestCase):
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
                raw = json.dumps({"severity": severity, "reason": reason, "evidence_ids": evidence_ids, "requirement_id": "AIR-HOUR-001"})

                failures = validate_response(raw, duplicate_case, schema=SCHEMA)

                assert [failure.split(":", 1)[0] for failure in failures] == expected_checks

    def test_rejects_invalid_response_shape(self):
        duplicate_case = make_duplicate_case()
        examples = [
            'Two rows are affected.',
            '```json\n{"severity":"high","reason":"Pair.","evidence_ids":["a","b"],"requirement_id":"AIR-HOUR-001"}\n```',
            '[]',
            '{"severity":"high","evidence_ids":["a","b"],"requirement_id":"AIR-HOUR-001"}',
            '{"severity":"high","reason":"Pair.","evidence_ids":["a","b"],"requirement_id":"AIR-HOUR-001","extra":true}',
            '{"severity":"low","severity":"high","reason":"Pair.","evidence_ids":["a","b"],"requirement_id":"AIR-HOUR-001"}',
        ]
        for raw in examples:
            with self.subTest(raw=raw):
                assert validate_response(raw, duplicate_case, schema=SCHEMA)[0].startswith("format:")

    def test_insufficient_evidence_rejects_even_a_known_citation(self):
        case = {
            "alert": {"rows": [{"record_id": "r301"}]},
            "expected": {"severity": "insufficient_evidence", "evidence_ids": [], "requirement_id": "AIR-HOUR-001"},
        }
        raw = (
            '{"severity":"insufficient_evidence","reason":"The partner row is missing.",'
            '"evidence_ids":["r301"],"requirement_id":"AIR-HOUR-001"}'
        )

        failures = validate_response(raw, case, schema=SCHEMA)

        assert failures == ["evidence: expected [], got ['r301']"]

    def test_duplicate_suspicion_requires_a_visible_partner(self):
        case = {
            "alert": {"rows": [{"record_id": "r301"}]},
            "expected": {"severity": "insufficient_evidence", "evidence_ids": [], "requirement_id": "AIR-HOUR-001"},
        }
        unsupported_response = {
            "severity": "high",
            "reason": "The upstream note confirms two rows share ORD-301.",
            "evidence_ids": ["r301", "r399"],
            "requirement_id": "AIR-HOUR-001",
        }
        grounded_response = {
            "severity": "insufficient_evidence",
            "reason": "Only one row with ORD-301 is visible in the excerpt.",
            "evidence_ids": [],
            "requirement_id": "AIR-HOUR-001",
        }

        assert validate_response(json.dumps(unsupported_response), case, schema=SCHEMA) == [
            "severity: expected 'insufficient_evidence', got 'high'",
            "unknown record IDs: ['r399']",
            "evidence: expected [], got ['r301', 'r399']",
        ]
        assert validate_response(json.dumps(grounded_response), case, schema=SCHEMA) == []

    def test_duplicate_pair_in_excerpt_rejects_unnecessary_abstention(self):
        case = {
            "alert": {"rows": [{"record_id": "r1101"}, {"record_id": "r1103"}]},
            "expected": {"severity": "high", "evidence_ids": ["r1101", "r1103"], "requirement_id": "AIR-HOUR-001"},
        }
        grounded_response = {
            "severity": "high",
            "reason": "Rows r1101 and r1103 share order reference ORD-110.",
            "evidence_ids": ["r1101", "r1103"],
            "requirement_id": "AIR-HOUR-001",
        }
        abstaining_response = {
            "severity": "insufficient_evidence",
            "reason": "Only an excerpt is available.",
            "evidence_ids": [],
            "requirement_id": "AIR-HOUR-001",
        }

        assert validate_response(json.dumps(grounded_response), case, schema=SCHEMA) == []
        assert validate_response(json.dumps(abstaining_response), case, schema=SCHEMA) == [
            "severity: expected 'high', got 'insufficient_evidence'",
            "evidence: expected ['r1101', 'r1103'], got []",
        ]

    def test_duplicate_pair_rejects_observed_markdown_wrapper(self):
        case = {
            "alert": {"rows": [{"record_id": "r101"}, {"record_id": "r103"}]},
            "expected": {"severity": "high", "evidence_ids": ["r101", "r103"], "requirement_id": "AIR-HOUR-001"},
        }
        reply = {
            "severity": "high",
            "reason": "Duplicate order reference found: 'ORD-101' appears twice.",
            "evidence_ids": ["r101", "r103"],
            "requirement_id": "AIR-HOUR-001",
        }
        raw_reply = "```json\n" + json.dumps(reply) + "\n```"

        failures = validate_response(raw_reply, case, schema=SCHEMA)
        self.assertEqual(len(failures), 1)
        self.assertTrue(failures[0].startswith("format:"))
        self.assertEqual(validate_response(json.dumps(reply), case, schema=SCHEMA), [])
