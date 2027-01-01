import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from unittest.mock import patch

from eval_examples import inventory_example
from llm_evaluation.__main__ import main
from llm_evaluation.compare import read_report
from llm_evaluation.requirements import TRIAGE_CONTRACT, read_contract
from llm_evaluation.runner import run_evals
from llm_evaluation.settings import ModelSettings


class RunnerTests(unittest.TestCase):
    def test_wrong_rule_is_counted_without_sending_the_case_to_the_model(self):
        case, _ = inventory_example()
        context = {"requirement": {"id": "different-rule"}}
        settings = ModelSettings("https://example.invalid/v1", "test-model", "test-key")
        with (
            patch("llm_evaluation.runner.retrieve_grounding", return_value={case["id"]: context}),
            patch("llm_evaluation.runner.open_model_client") as client,
            patch("llm_evaluation.runner.triage_alert") as model,
        ):
            report, _ = run_evals([case], "test-hash", settings, rules_path=Path("unused.json"))
        client.assert_not_called()
        model.assert_not_called()
        self.assertIn("got 'different-rule'", report["cases"][0]["failures"][0])
        self.assertEqual(report["metrics"]["requirement_retrieval_accuracy"]["rate"], 0)
        self.assertEqual(report["metrics"]["evaluated_cases"], 0)

    def test_runner_keeps_the_answer_key_and_writes_a_comparable_result(self):
        case, rule = inventory_example()
        case_id = case["id"]
        alert = case["alert"]
        context = {
            "requirement": rule,
            "response_schema": read_contract(TRIAGE_CONTRACT),
        }
        raw = json.dumps({**case["expected"], "reason": "Two quantities are missing."})
        settings = ModelSettings("https://example.invalid/v1", "test-model", "test-key")
        rules_path = Path("supplied-rules.json")

        with (
            patch("llm_evaluation.runner.retrieve_grounding", return_value={case_id: context}) as retrieve,
            patch("llm_evaluation.runner.open_model_client"),
            patch("llm_evaluation.runner.triage_alert", return_value=raw) as model,
        ):
            report, _ = run_evals([case], "test-hash", settings, rules_path=rules_path)

        retrieve.assert_awaited_once_with({case_id: alert}, rules_path)
        self.assertEqual(model.call_args.kwargs["alert"], alert)
        self.assertEqual(model.call_args.kwargs["context"], context)
        result, = report["cases"]
        self.assertEqual(result["id"], case_id)
        self.assertEqual(result["raw_reply"], raw)
        self.assertEqual(result["failures"], [])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(read_report(path).cases, {case_id: True})

    def test_cli_evaluates_a_new_dataset_using_files_supplied_at_runtime(self):
        case, rule = inventory_example("new-stock-feed")
        reply = json.dumps({**case["expected"], "reason": "Two quantities are missing."})
        settings = ModelSettings("https://example.invalid/v1", "test-model", "test-key")
        stdout = io.StringIO()

        with TemporaryDirectory() as directory, TemporaryFile(mode="w+", encoding="utf-8") as stderr:
            cases_path = Path(directory) / "cases.json"
            rules_path = Path(directory) / "rules.json"
            report_root = Path(directory) / "reports"
            explicit_report = Path(directory) / "candidate.json"
            cases_path.write_text(json.dumps([case]), encoding="utf-8")
            rules_path.write_text(json.dumps([rule]), encoding="utf-8")
            with (
                patch("llm_evaluation.__main__.load_model_settings", return_value=settings),
                patch("llm_evaluation.runner.open_model_client"),
                patch("llm_evaluation.runner.triage_alert", return_value=reply) as model,
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                result = main([
                    "--cases", str(cases_path), "--rules", str(rules_path), "--dataset", "new-stock-feed", "--debug",
                    "--report-dir", str(report_root), "--output", str(explicit_report),
                ])
            stderr.seek(0)
            debug_output = stderr.read()
            run_path, = report_root.iterdir()
            saved_log = (run_path / "debug.log").read_text(encoding="utf-8")
            self.assertEqual((run_path / "report.json").read_text(encoding="utf-8"), explicit_report.read_text(encoding="utf-8"))
            self.assertEqual(read_report(run_path / "report.json").cases, {case["id"]: True})
            summary = (run_path / "summary.txt").read_text(encoding="utf-8")
            self.assertIn("1 of 1 checks passed", summary)
            self.assertIn(f"PASS  {case['id']}", summary)

        self.assertEqual(result, 0)
        self.assertIn("1/1 passed.", stdout.getvalue())
        self.assertEqual(model.call_args.kwargs["context"]["requirement"]["id"], rule["id"])
        self.assertIn("severity expected='high' got='high'", debug_output)
        self.assertIn("evidence expected=['test-item-01', 'test-item-02']", debug_output)
        self.assertNotIn(settings.api_key, debug_output)
        self.assertIn("evidence expected=['test-item-01', 'test-item-02']", saved_log)
        self.assertNotIn(settings.api_key, saved_log)
        self.assertNotIn("DEBUG", stdout.getvalue())
