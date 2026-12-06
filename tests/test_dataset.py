from pathlib import Path
import unittest

import json

from llm_data_quality_evals.grading import grade_response
from llm_data_quality_evals.cases import load_cases


class BundledCasesTests(unittest.TestCase):
    def test_seed_case_ids_are_unique(self):
        seed_cases, _ = load_cases(Path(__file__).resolve().parents[1] / "src/llm_data_quality_evals/data/alerts.json")
        case_ids = [case["id"] for case in seed_cases]
        assert case_ids
        assert len(case_ids) == len(set(case_ids))

    def test_seed_case_label_matches_the_response_contract(self):
        cases, _ = load_cases(Path(__file__).resolve().parents[1] / "src/llm_data_quality_evals/data/alerts.json")
        for case in cases:
            with self.subTest(case=case["id"]):
                row_ids = [row["record_id"] for row in case["alert"]["rows"]]
                self.assertEqual(len(row_ids), len(set(row_ids)))
                expected = case["expected"]
                severity = expected["severity"]
                evidence_count = len(expected["evidence_ids"])
                if severity == "high":
                    self.assertGreaterEqual(evidence_count, 2)
                elif severity == "medium":
                    self.assertEqual(evidence_count, 1)
                else:
                    self.assertEqual(evidence_count, 0)
                reply = {**expected, "reason": "Reference reply."}
                self.assertEqual(grade_response(json.dumps(reply), case), [])
