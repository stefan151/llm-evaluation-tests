from tempfile import TemporaryDirectory
from pathlib import Path
import asyncio
import json
import sys

import unittest

from llm_alert_workflow.knowledge import ALERT_CONTRACT, TRIAGE_CONTRACT, search_requirements
from llm_alert_workflow.rag import grounded_prompt, retrieve_grounding

from llm_data_quality_evals.grading import grade_response
from llm_data_quality_evals.public_data import scan_dataset


def make_air_scan(tmp_path):
    path = tmp_path / "beijing_pm25.csv"
    path.write_text(
        "No,year,month,day,hour,pm2.5\n"
        "1,2010,1,1,0,NA\n"
        "2,2010,1,1,1,0\n"
        "3,2010,1,1,2,-1\n",
        encoding="utf-8",
    )
    return scan_dataset(tmp_path, "beijing_pm25")


class GroundingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def test_retrieval_prioritizes_the_rule_for_the_selected_dataset(self):
        examples = [
            ('bike_hourly', 'duplicate timestamp', 'BIKE-HOUR-001'),
            ('beijing_pm25', 'duplicate timestamp', 'AIR-HOUR-001'),
            ('bike_hourly', 'reconcile total rentals', 'BIKE-TOTAL-001'),
            ('beijing_pm25', 'missing pm25', 'AIR-MISSING-001'),
            ('beijing_pm25', 'range pm25', 'AIR-RANGE-001'),
        ]
        for dataset, query, rule in examples:
            with self.subTest(dataset=dataset):
                hits = search_requirements(dataset, query)

                assert hits[0]["id"] == rule
                assert all(hit["dataset"] == dataset for hit in hits)

    def test_unrelated_query_returns_no_requirements(self):
        assert search_requirements("bike_hourly", "invoices") == []

    def test_grounded_case_rejects_a_rule_citation_from_another_dataset(self):
        public_air_scan = make_air_scan(self.tmp_path)
        case = next(case for case in public_air_scan["cases"] if case["id"] == "AIR-MISSING-001")
        reply = {**case["expected"], "reason": "One row has a null measurement."}
        assert grade_response(json.dumps(reply), case) == []

        reply["requirement_id"] = "BIKE-TOTAL-001"
        assert grade_response(json.dumps(reply), case) == [
            "requirement citation: expected 'AIR-MISSING-001', got 'BIKE-TOTAL-001'"
        ]

    def test_mcp_exposes_contracts_and_scans_only_configured_datasets(self):
        tmp_path = self.tmp_path
        public_air_scan = make_air_scan(self.tmp_path)
        import mcp
        server = mcp.StdioServerParameters(
            command=sys.executable,
            args=["-m", "llm_alert_workflow.mcp_server", "--data-dir", str(tmp_path)],
        )

        async def inspect():
            with (tmp_path / "mcp.stderr.log").open("w", encoding="utf-8") as log:
                transport = mcp.stdio_client(server, errlog=log)
                async with mcp.Client(transport, read_timeout_seconds=20.0) as client:
                    tools = await client.list_tools()
                    resources = await client.list_resources()
                    report = await client.call_tool("scan_dataset", {"dataset": "beijing_pm25"})
                    unknown = await client.call_tool("scan_dataset", {"dataset": "../outside"})

            assert {tool.name for tool in tools.tools} == {"scan_dataset", "search_requirements"}
            assert {str(resource.uri) for resource in resources.resources} == {
                ALERT_CONTRACT, TRIAGE_CONTRACT
            }
            assert report.structured_content["rows_scanned"] == public_air_scan["rows_scanned"]
            assert report.structured_content["affected_rows_by_requirement"]["AIR-MISSING-001"] == 1
            assert "expected" not in json.dumps(report.structured_content)
            assert unknown.is_error

        asyncio.run(inspect())

    def test_live_prompt_context_retrieves_a_rule_and_contract_over_mcp(self):
        public_air_scan = make_air_scan(self.tmp_path)
        case = next(case for case in public_air_scan["cases"] if case["id"] == "AIR-MISSING-001")

        context = asyncio.run(retrieve_grounding({case["id"]: case["alert"]}))[case["id"]]
        prompt = grounded_prompt(context, "candidate")

        assert context["alert_schema"]["$id"] == ALERT_CONTRACT
        assert context["response_schema"]["$id"] == TRIAGE_CONTRACT
        assert context["requirement"]["id"] == "AIR-MISSING-001"
        assert "AIR-MISSING-001" in prompt
        assert "r000001" not in prompt
        reply = {**case["expected"], "reason": "One row has a null measurement."}
        assert grade_response(json.dumps(reply), case, schema=context["response_schema"]) == []
