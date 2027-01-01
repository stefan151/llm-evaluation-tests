import io
import json
import sqlite3
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from email.message import Message
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import pytest
from openai import OpenAI

from llm_evaluation.__main__ import main
from llm_evaluation.compare import read_report
from llm_evaluation.quality import LAYERS
from llm_evaluation.scan_alerts import build_scan_cases
from llm_evaluation.settings import ModelSettings


@pytest.mark.integration
class QualityScanTests(unittest.TestCase):
    def setUp(self):
        reports = TemporaryDirectory()
        self.addCleanup(reports.cleanup)
        self.report_dir = Path(reports.name)

    def scan(self, *args):
        stdout = io.StringIO()
        with (
            patch("llm_evaluation.scan._evaluate_dataset", return_value=({"cases": [], "passed": 0}, {})) as evaluate,
            redirect_stdout(stdout),
        ):
            self.assertEqual(main(["scan", "--report-dir", str(self.report_dir), *args]), 0)
        return json.loads(stdout.getvalue()), evaluate.call_args.args[3]

    def test_unknown_csv_dataset_runs_all_layers_by_default(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "orders.csv"
            path.write_text("order_id,amount,active\nA,10,true\nA,10,true\nA,11,false\nB,12,true\nC,100,\n", encoding="utf-8")

            report, layers = self.scan("--dataset", str(path))
            _, key_layers = self.scan("--dataset", str(path), "--layer", "duplicates", "--columns", "order_id")

        self.assertEqual(report["rows_scanned"], 5)
        self.assertEqual(set(layers), {"profile", "duplicates", "outliers"})
        self.assertEqual(layers["profile"]["columns"]["amount"], {
            "type": "integer", "missing_count": 0, "distinct_count": 4,
            "sample_values": ["10", "11", "12", "100"], "min": 10, "max": 100,
        })
        self.assertEqual(layers["profile"]["columns"]["active"]["missing_count"], 1)
        self.assertEqual(layers["duplicates"]["groups"], [[1, 2]])
        self.assertEqual(layers["outliers"]["columns"]["amount"]["rows"], [{"row_number": 5, "value": 100}])
        self.assertEqual(set(key_layers), {"duplicates"})
        self.assertEqual(key_layers["duplicates"]["groups"], [[1, 2, 3]])

    def test_json_endpoint_without_file_extension_uses_its_content_type(self):
        response = io.BytesIO(b'{"rows":[{"sku":"001","quantity":2.5},{"sku":"002"}]}')
        response.headers = Message()
        response.headers["Content-Type"] = "application/json; charset=utf-8"

        with patch("llm_evaluation.scan.urlopen", return_value=response):
            report, layers = self.scan("--dataset", "https://example.invalid/inventory", "--layer", "profile")

        columns = layers["profile"]["columns"]
        self.assertEqual(report["rows_scanned"], 2)
        self.assertFalse(report["input"]["truncated"])
        self.assertEqual(columns["sku"]["type"], "string")
        self.assertEqual(columns["quantity"]["missing_count"], 1)
        self.assertEqual(columns["quantity"]["max"], 2.5)

    def test_debug_shows_parsed_rows_and_duplicate_matches_on_stderr(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "orders.json"
            path.write_text(json.dumps([{"order_id": "A", "amount": 10}, {"order_id": "A"}]), encoding="utf-8")
            args = ("--dataset", str(path), "--layer", "duplicates", "--columns", "order_id")
            debug_output = io.StringIO()
            normal_output = io.StringIO()

            with redirect_stderr(debug_output):
                debug_report, _ = self.scan(*args, "--debug")
            with redirect_stderr(normal_output):
                normal_report, _ = self.scan(*args)

        self.assertEqual(debug_report, normal_report)
        normal_path = Path(normal_output.getvalue().strip().removeprefix("Run files: "))
        self.assertEqual(normal_path.parent, self.report_dir)
        self.assertNotIn("DEBUG", normal_output.getvalue())
        self.assertIn("Parsing JSON rows", debug_output.getvalue())
        self.assertIn("{'order_id': 'A'}", debug_output.getvalue())
        self.assertIn("Duplicate match at rows [1, 2]", debug_output.getvalue())
        self.assertEqual(len(list(self.report_dir.iterdir())), 2)
        self.assertEqual(json.loads((normal_path / "report.json").read_text(encoding="utf-8")), normal_report)
        log = (normal_path / "debug.log").read_text(encoding="utf-8")
        self.assertIn("Duplicate match at rows [1, 2]", log)
        self.assertIn("Elapsed time", log)
        self.assertNotIn("Parsed row 1", log)

    def test_scan_error_keeps_the_log_without_a_completed_report(self):
        with TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            path = Path(directory) / "bad.csv"
            path.write_text("order_id,amount\n1\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as error:
                main(["scan", "--dataset", str(path), "--report-dir", str(self.report_dir)])

        self.assertEqual(error.exception.code, 2)
        run_path, = self.report_dir.iterdir()
        log = (run_path / "debug.log").read_text(encoding="utf-8")
        self.assertIn("CSV data row 1 has 1 fields. Expected 2.", log)
        summary = (run_path / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("CSV data row 1 has 1 fields. Expected 2.", summary)
        self.assertFalse((run_path / "report.json").exists())

    def test_summary_shows_readable_reply_fields_even_when_the_rule_id_is_missing(self):
        replies = {
            "profile": {"severity": "low", "requirement_id": "profile-missing-values", "evidence_ids": [], "reason": "All cells are populated."},
            "duplicates": {"severity": "low", "evidence_ids": [], "reason": "No duplicates found."},
            "outliers": {"severity": "high", "requirement_id": "outliers-iqr", "evidence_ids": ["3", "4"], "reason": "Two outliers."},
        }
        settings = ModelSettings("http://example.invalid/v1", "test-model", "test-key")
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / "orders.csv"
            path.write_text("id,amount\nA,10\nA,10\nB,11\nC,12\nD,100\nE,11\nF,11\n", encoding="utf-8")
            with (
                patch("llm_evaluation.scan.load_model_settings", return_value=settings),
                patch("llm_evaluation.runner.open_model_client"),
                patch("llm_evaluation.runner.triage_alert", side_effect=lambda client, **args: json.dumps(replies[args["alert"]["check"]])),
            ):
                self.assertEqual(main(["scan", "--dataset", str(path), "--report-dir", str(self.report_dir)]), 1)

        run_path, = self.report_dir.iterdir()
        summary = (run_path / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("1 of 3 checks passed", summary)
        self.assertIn("'requirement_id' is a required property", summary)
        self.assertIn("Model returned severity 'low'", summary)
        self.assertIn("Missing expected rows 2 (1, 2)", summary)
        self.assertIn("Missing expected rows 1 (5)", summary)
        self.assertIn("Unexpected cited rows 2 (3, 4)", summary)
        self.assertIn("'amount' [9, 13] flagged 1 (row 5 = 100)", summary)

    def test_local_sqlite_table_feeds_the_same_layers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "inventory #1.sqlite"
            with closing(sqlite3.connect(path)) as connection:
                with connection:
                    connection.execute('CREATE TABLE "order items" (amount INTEGER)')
                    connection.executemany('INSERT INTO "order items" VALUES (?)', [(4,), (4,), (7,)])

            report, layers = self.scan("--dataset", str(path), "--table", "order items")

        self.assertEqual(report["rows_scanned"], 3)
        self.assertEqual(layers["profile"]["columns"]["amount"]["min"], 4)
        self.assertEqual(layers["duplicates"]["duplicate_row_count"], 1)

    def test_scan_sends_the_same_raw_table_and_retrieves_reusable_rules(self):
        source_rows = [("A", "10"), ("B", "11"), ("C", "12"), ("D", "100"), ("E", ""), ("A", "10")]
        source_rows.extend((f"SKU{number}", str(11 + number % 2)) for number in range(35))
        expected_replies = {
            "profile": ("medium", "profile-missing-values", ["5"]),
            "duplicates": ("high", "duplicates-exact-rows", ["1", "6"]),
            "outliers": ("medium", "outliers-iqr", ["4"]),
        }
        requests = []

        def respond(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            instructions, evidence = json.loads(request.content)["messages"]
            alert = json.loads(evidence["content"])
            severity, rule_id, ids = expected_replies[alert["check"]]
            prompt = instructions["content"]
            self.assertIn(f'Start with {{"requirement_id":"{rule_id}",', prompt)
            self.assertIn("Response schema", prompt)
            self.assertIn("two or more", prompt)
            self.assertIn('3. "evidence_ids"', prompt)
            self.assertNotIn("expected", alert)
            if alert["check"] == "duplicates":
                self.assertIn("including its first occurrence", prompt)
            if alert["check"] == "outliers":
                self.assertIn("linear interpolation", prompt)
                self.assertIn("including repeats", prompt)
                self.assertNotIn("below 9.5 or above 13.5", prompt)
            requests.append(alert)
            reply = {"severity": severity, "requirement_id": rule_id, "evidence_ids": ids, "reason": "Evidence agrees."}
            return httpx.Response(200, json={
                "id": "test-response", "model": "test-model", "object": "chat.completion", "created": 0,
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps(reply),
                }}],
            })

        settings = ModelSettings("http://example.invalid/v1", "test-model", "test-key")
        stdout = io.StringIO()
        client = OpenAI(
            base_url=settings.base_url, api_key=settings.api_key,
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "orders.csv"
            path.write_text("id,amount\n" + "".join(f"{name},{amount}\n" for name, amount in source_rows), encoding="utf-8")
            with (
                patch("llm_evaluation.scan.load_model_settings", return_value=settings),
                patch("llm_evaluation.runner.open_model_client", return_value=client),
                redirect_stdout(stdout),
            ):
                self.assertEqual(main(["scan", "--dataset", str(path), "--report-dir", str(self.report_dir)]), 0)
            run_path, = self.report_dir.iterdir()
            report_path = run_path / "report.json"
            self.assertEqual(report_path.read_text(encoding="utf-8"), stdout.getvalue())
            self.assertTrue(all(read_report(report_path).cases.values()))
            log = (run_path / "debug.log").read_text(encoding="utf-8")
            self.assertIn("MCP retrieval took", log)
            self.assertIn("Received reply for case 'duplicates'", log)
            self.assertIn("evidence expected=['1', '6'] got=['1', '6']", log)

        report = json.loads(stdout.getvalue())
        evaluation = report["model_evaluation"]
        self.assertEqual(evaluation["passed"], 3)
        self.assertEqual(evaluation["metrics"]["tokens"], {
            "measured_cases": 3, "input_tokens": 30, "output_tokens": 15,
        })
        self.assertEqual(len(requests), 3)
        self.assertEqual([case["failures"] for case in evaluation["cases"]], [[], [], []])
        expected_rows = [[str(position), name, amount or None] for position, (name, amount) in enumerate(source_rows, 1)]
        for alert in requests:
            self.assertEqual(alert["columns"], ["id", "amount"])
            self.assertEqual(alert["rows"], expected_rows)
        self.assertNotIn("layers", report)
        self.assertTrue(all("alert" not in case for case in evaluation["cases"]))

    def test_clean_input_still_supplies_a_model_case_for_each_layer(self):
        columns = ["identifier"]
        rows = [("A",), ("B",)]
        findings = {name: layer(columns, rows) for name, layer in LAYERS.items()}
        rules = {name: {"id": name, "check": name, "field": "table"} for name in LAYERS}
        cases = build_scan_cases("clean.json", columns, rows, findings, rules)

        self.assertEqual([case["alert"]["check"] for case in cases], ["profile", "duplicates", "outliers"])
        self.assertEqual([case["expected"]["severity"] for case in cases], ["low", "low", "insufficient_evidence"])

    def test_dataset_row_limit_feeds_the_same_prefix_to_python_and_the_model(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "orders.json"
            path.write_text('[{"amount": 1}, {"amount": 2}, {"amount": 100, "extra": true}]', encoding="utf-8")
            stdout = io.StringIO()
            with (
                patch("llm_evaluation.scan._evaluate_dataset", return_value=({"cases": [], "passed": 0}, {})) as evaluate,
                redirect_stdout(stdout),
            ):
                self.assertEqual(main(["scan", "--dataset", str(path), "--max-rows", "2", "--report-dir", str(self.report_dir)]), 0)

        report = json.loads(stdout.getvalue())
        self.assertEqual(report["rows_scanned"], 2)
        self.assertTrue(report["input"]["truncated"])
        self.assertEqual(evaluate.call_args.args[1:3], (["amount"], [(1,), (2,)]))
        self.assertEqual(evaluate.call_args.args[3]["profile"]["columns"]["amount"]["max"], 2)


if __name__ == "__main__":
    unittest.main()
