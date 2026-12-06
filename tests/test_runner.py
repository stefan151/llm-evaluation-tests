import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from llm_evaluation.__main__ import run_evals
from llm_evaluation.cases import load_cases
from llm_evaluation.compare import read_report
from llm_evaluation.requirements import TRIAGE_CONTRACT, read_contract
from llm_evaluation.settings import ModelSettings


class RunnerTests(unittest.TestCase):
    def test_runner_keeps_the_answer_key_and_writes_a_comparable_result(self):
        cases, _ = load_cases(dataset="beijing_pm25")
        case = next(case for case in cases if case["id"] == "AIR-MISSING-001")
        case_id = case["id"]
        alert = case["alert"]
        context = {
            "requirement": {"id": case_id},
            "response_schema": read_contract(TRIAGE_CONTRACT),
        }
        raw = json.dumps({**case["expected"], "reason": "Two readings are missing."})
        settings = ModelSettings("http://localhost:1234/v1", "test-model", "local-only")

        with (
            patch("llm_evaluation.__main__.retrieve_grounding", return_value={case_id: context}) as retrieve,
            patch("llm_evaluation.__main__.open_model_client"),
            patch("llm_evaluation.__main__.triage_alert", return_value=raw) as model,
        ):
            report = run_evals([case], "test-hash", settings)

        retrieve.assert_awaited_once_with({case_id: alert})
        self.assertEqual(model.call_args.kwargs["alert"], alert)
        self.assertEqual(model.call_args.kwargs["context"], context)
        self.assertEqual(report["cases"], [{"id": case_id, "raw_reply": raw, "failures": []}])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(read_report(path).cases, {case_id: True})
