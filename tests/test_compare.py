import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_evaluation.compare import Report, main, read_report, summarize


class CompareTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def test_comparison_identifies_fixed_regressed_and_persistent_failures(self):
        baseline = Report("test-model", "chat", "baseline", "abc", {
            "fixed_case": False, "regressed_case": True, "still_fails": False,
        })
        candidate = replace(baseline, prompt="candidate", cases={
            "fixed_case": True, "regressed_case": False, "still_fails": False,
        })

        assert summarize(baseline, candidate).splitlines() == [
            "Model: test-model (chat)",
            "Baseline: 1/3 passed",
            "Candidate: 1/3 passed",
            "Fixed: fixed_case",
            "Regressed: regressed_case",
            "Failed in both: still_fails",
        ]

    def test_comparison_rejects_unpaired_runs(self):
        examples = [
            ({'model': 'other-model'}, 'same API and model'),
            ({'api': 'responses'}, 'same API and model'),
            ({'dataset': 'new-hash'}, 'same dataset and selected cases'),
            ({'cases': {'other-case': True}}, 'same dataset and selected cases'),
        ]
        for changes, message in examples:
            with self.subTest(changes=changes):
                baseline = Report("test-model", "chat", "baseline", "abc", {"case": True})
                candidate = replace(baseline, prompt="candidate", **changes)

                with self.assertRaisesRegex(ValueError, message):
                    summarize(baseline, candidate)

    def test_read_report_distinguishes_grading_failures_from_run_errors(self):
        path = self.tmp_path / "baseline.json"
        case = {"id": "example", "raw_reply": "text", "failures": ["format"]}
        report = {
            "model": "test-model",
            "api": "chat",
            "prompt": "baseline",
            "dataset": "abc",
            "cases": [case],
        }
        path.write_text(json.dumps(report), encoding="utf-8")
        self.assertEqual(read_report(path).cases, {"example": False})

        del case["raw_reply"]
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no completed model reply"):
            read_report(path)

    def test_debug_reports_each_case_comparison_on_stderr(self):
        baseline_path = self.tmp_path / "baseline.json"
        candidate_path = self.tmp_path / "candidate.json"
        report = {"model": "test-model", "api": "chat", "dataset": "abc"}
        case = {"id": "example", "raw_reply": "text"}
        baseline_path.write_text(json.dumps({
            **report, "prompt": "baseline", "cases": [{**case, "failures": ["format"]}],
        }), encoding="utf-8")
        candidate_path.write_text(json.dumps({
            **report, "prompt": "candidate", "cases": [{**case, "failures": []}],
        }), encoding="utf-8")
        stdout = io.StringIO()
        stderr = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):
            main([str(baseline_path), str(candidate_path), "--debug"])

        self.assertIn("Fixed: example", stdout.getvalue())
        self.assertNotIn("DEBUG", stdout.getvalue())
        self.assertIn("Case 'example': baseline=FAIL, candidate=PASS", stderr.getvalue())
