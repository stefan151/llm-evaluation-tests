import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from eval_examples import inventory_example
from llm_evaluation.__main__ import main, run_evals
from llm_evaluation.compare import read_report
from llm_evaluation.requirements import TRIAGE_CONTRACT, read_contract
from llm_evaluation.settings import ModelSettings


class RunnerTests(unittest.TestCase):
    def test_runner_keeps_the_answer_key_and_writes_a_comparable_result(self):
        case, rule = inventory_example()
        case_id = case["id"]
        alert = case["alert"]
        context = {
            "requirement": rule,
            "response_schema": read_contract(TRIAGE_CONTRACT),
        }
        raw = json.dumps({**case["expected"], "reason": "Two quantities are missing."})
        settings = ModelSettings("http://localhost:1234/v1", "test-model", "local-only")
        rules_path = Path("supplied-rules.json")

        with (
            patch("llm_evaluation.__main__.retrieve_grounding", return_value={case_id: context}) as retrieve,
            patch("llm_evaluation.__main__.open_model_client"),
            patch("llm_evaluation.__main__.triage_alert", return_value=raw) as model,
        ):
            report = run_evals([case], "test-hash", settings, rules_path=rules_path)

        retrieve.assert_awaited_once_with({case_id: alert}, rules_path)
        self.assertEqual(model.call_args.kwargs["alert"], alert)
        self.assertEqual(model.call_args.kwargs["context"], context)
        self.assertEqual(report["cases"], [{"id": case_id, "raw_reply": raw, "failures": []}])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(read_report(path).cases, {case_id: True})

    def test_cli_evaluates_a_new_dataset_using_files_supplied_at_runtime(self):
        case, rule = inventory_example("new-stock-feed")
        reply = json.dumps({**case["expected"], "reason": "Two quantities are missing."})
        settings = ModelSettings("http://localhost:1234/v1", "test-model", "local-only")
        stdout = io.StringIO()

        with TemporaryDirectory() as directory:
            cases_path = Path(directory) / "cases.json"
            rules_path = Path(directory) / "rules.json"
            cases_path.write_text(json.dumps([case]), encoding="utf-8")
            rules_path.write_text(json.dumps([rule]), encoding="utf-8")
            with (
                patch("llm_evaluation.__main__.load_model_settings", return_value=settings),
                patch("llm_evaluation.__main__.open_model_client"),
                patch("llm_evaluation.__main__.triage_alert", return_value=reply) as model,
                redirect_stdout(stdout),
            ):
                result = main(["--cases", str(cases_path), "--rules", str(rules_path), "--dataset", "new-stock-feed"])

        self.assertEqual(result, 0)
        self.assertIn("1/1 passed.", stdout.getvalue())
        self.assertEqual(model.call_args.kwargs["context"]["requirement"]["id"], rule["id"])
