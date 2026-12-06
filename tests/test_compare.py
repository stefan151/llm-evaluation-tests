from tempfile import TemporaryDirectory
from pathlib import Path
from dataclasses import replace
from xml.etree import ElementTree

import unittest

from llm_data_quality_evals.compare import Report, read_report, summarize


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
        tmp_path = self.tmp_path
        examples = [
            True,
            False,
        ]
        for has_reply in examples:
            with self.subTest(has_reply=has_reply):
                suite = ElementTree.Element("testsuite")
                properties = ElementTree.SubElement(suite, "properties")
                for name, value in [
                    ("eval_model", "test-model"),
                    ("eval_api", "chat"),
                    ("eval_prompt", "baseline"),
                    ("eval_dataset", "abc"),
                ]:
                    ElementTree.SubElement(properties, "property", name=name, value=value)
                case = ElementTree.SubElement(suite, "testcase", name="test_model_triages_alert[example]")
                ElementTree.SubElement(case, "failure")
                if has_reply:
                    ElementTree.SubElement(case, "system-out").text = "Prompt: baseline\nRaw response:\ntext"
                report_path = tmp_path / "baseline.xml"
                ElementTree.ElementTree(suite).write(report_path)

                if has_reply:
                    assert read_report(report_path).cases == {"example": False}
                else:
                    with self.assertRaisesRegex(ValueError, "no completed model reply"):
                        read_report(report_path)
