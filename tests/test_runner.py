import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from llm_alert_workflow.settings import ModelSettings
from llm_data_quality_evals.__main__ import run_evals
from llm_data_quality_evals.compare import read_report


class RunnerTests(unittest.TestCase):
    def test_runner_keeps_the_answer_key_and_writes_a_comparable_result(self):
        alert = {"rows": [{"record_id": "r1"}]}
        case = {
            "id": "missing",
            "alert": alert,
            "expected": {"severity": "medium", "evidence_ids": ["r1"]},
        }
        raw = '{"severity":"medium","reason":"One missing value.","evidence_ids":["r1"]}'
        settings = ModelSettings("http://localhost:1234/v1", "test-model", "local-only")

        with (
            patch("llm_data_quality_evals.__main__.open_model_client"),
            patch("llm_data_quality_evals.__main__.triage_alert", return_value=raw) as model,
        ):
            report = run_evals([case], "test-hash", settings)

        self.assertEqual(model.call_args.kwargs["alert"], alert)
        self.assertEqual(report["cases"], [{"id": "missing", "raw_reply": raw, "failures": []}])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(read_report(path).cases, {"missing": True})
