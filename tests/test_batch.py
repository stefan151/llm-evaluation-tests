from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import json

from llm_data_quality_evals.batch import generate_orders, scan_orders
from llm_data_quality_evals.grading import grade_response


class BatchCasesTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def test_batch_scan_recovers_the_injected_issues_in_10000_orders(self):
        tmp_path = self.tmp_path
        orders = tmp_path / "orders.csv"
        injected = generate_orders(orders, row_count=10_000, seed=42)

        report = scan_orders(orders)

        assert report["rows_scanned"] == 10_000
        assert {
            check: finding["affected_rows"] for check, finding in report["findings"].items()
        } == {"duplicate": 4, "missing": 3, "outlier": 3}
        assert {
            check: finding["record_ids"] for check, finding in report["findings"].items()
        } == injected

        for case in report["cases"]:
            alert = case["alert"]
            assert alert["scope"] == "excerpt"
            assert len(alert["rows"]) == 4
            expected = case["expected"]
            assert expected["severity"] == "high"
            assert len(expected["evidence_ids"]) == 2
            assert set(expected["evidence_ids"]) <= set(injected[alert["check"]])
            if alert["check"] == "duplicate":
                cited = [row for row in alert["rows"] if row["record_id"] in expected["evidence_ids"]]
                assert len(cited) == 2
                assert cited[0]["order_ref"] == cited[1]["order_ref"]
            assert grade_response(json.dumps({**expected, "reason": "Reference reply."}), case) == []

    def test_scan_distinguishes_one_affected_row_in_a_complete_batch_from_an_excerpt(self):
        tmp_path = self.tmp_path
        orders = tmp_path / "orders.csv"
        complete = (
            "record_id,order_ref,customer_ref,amount_usd\n"
            "r1,ORD-1,,10\n"
            "r2,,C-2,0\n"
            "r3,  ,C-3,500\n"
        )
        orders.write_text(complete, encoding="utf-8")
        report = scan_orders(orders)
        assert report["findings"]["outlier"]["record_ids"] == []
        assert report["findings"]["duplicate"]["record_ids"] == []
        missing_case = next(case for case in report["cases"] if case["alert"]["check"] == "missing")
        assert missing_case["alert"]["scope"] == "complete"
        assert missing_case["expected"] == {"severity": "medium", "evidence_ids": ["r1"]}

        orders.write_text(complete + "r4,ORD-4,C-4,25\nr5,ORD-5,C-5,50\n", encoding="utf-8")
        report = scan_orders(orders)
        assert report["findings"]["missing"]["record_ids"] == ["r1"]
        missing_case = next(case for case in report["cases"] if case["alert"]["check"] == "missing")
        assert missing_case["alert"]["scope"] == "excerpt"
        assert missing_case["expected"] == {"severity": "insufficient_evidence", "evidence_ids": []}
