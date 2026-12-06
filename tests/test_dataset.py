import json
import unittest

from jsonschema import validate

from llm_evaluation.cases import load_cases
from llm_evaluation.requirements import ALERT_CONTRACT, TRIAGE_CONTRACT, read_contract
from llm_evaluation.validator import validate_response


class BundledCasesTests(unittest.TestCase):
    def test_dataset_selection_only_returns_its_alerts(self):
        cases, _ = load_cases(dataset="beijing_pm25")
        self.assertEqual({case["id"] for case in cases}, {"AIR-HOUR-001", "AIR-MISSING-001", "AIR-RANGE-001"})

    def test_seed_case_label_matches_the_response_contract(self):
        cases, _ = load_cases()
        alert_schema = read_contract(ALERT_CONTRACT)
        reply_schema = read_contract(TRIAGE_CONTRACT)
        for case in cases:
            with self.subTest(case=case["id"]):
                validate(case["alert"], alert_schema)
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
                self.assertEqual(validate_response(json.dumps(reply), case, schema=reply_schema), [])
