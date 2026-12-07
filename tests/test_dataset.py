import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from jsonschema import validate

from eval_examples import inventory_example
from llm_evaluation.cases import load_cases
from llm_evaluation.requirements import ALERT_CONTRACT, TRIAGE_CONTRACT, read_contract
from llm_evaluation.validator import validate_response


class SuppliedCasesTests(unittest.TestCase):
    def test_dataset_selection_filters_the_supplied_file(self):
        selected, _ = inventory_example("incoming_orders")
        other, _ = inventory_example("stock_snapshot")
        other["id"] = "snapshot-missing-quantity"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps({"cases": [selected, other]}), encoding="utf-8")
            cases, dataset_hash = load_cases(path, dataset="incoming_orders")
            _, full_hash = load_cases(path)

        self.assertEqual(cases, [selected])
        self.assertNotEqual(dataset_hash, full_hash)

    def test_supplied_case_matches_the_alert_and_response_contracts(self):
        case, _ = inventory_example()
        alert_schema = read_contract(ALERT_CONTRACT)
        reply_schema = read_contract(TRIAGE_CONTRACT)
        validate(case["alert"], alert_schema)

        reply = {**case["expected"], "reason": "Two rows have missing quantities."}
        self.assertEqual(validate_response(json.dumps(reply), case, schema=reply_schema), [])
