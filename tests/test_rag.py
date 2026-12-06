import asyncio
import json
import sys
import unittest

import mcp

from llm_evaluation.cases import load_cases
from llm_evaluation.rag import grounded_prompt, retrieve_grounding
from llm_evaluation.requirements import ALERT_CONTRACT, TRIAGE_CONTRACT, read_contract, search_requirements
from llm_evaluation.validator import validate_response


def missing_reading_case():
    cases, _ = load_cases(dataset="beijing_pm25")
    return next(case for case in cases if case["id"] == "AIR-MISSING-001")


class GroundingTests(unittest.TestCase):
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
        case = missing_reading_case()
        reply = {**case["expected"], "reason": "One row has a null measurement."}
        assert validate_response(json.dumps(reply), case, schema=read_contract(TRIAGE_CONTRACT)) == []

        reply["requirement_id"] = "BIKE-TOTAL-001"
        assert validate_response(json.dumps(reply), case, schema=read_contract(TRIAGE_CONTRACT)) == [
            "requirement citation: expected 'AIR-MISSING-001', got 'BIKE-TOTAL-001'"
        ]

    def test_mcp_exposes_requirements_and_contracts(self):
        server = mcp.StdioServerParameters(
            command=sys.executable,
            args=["-m", "llm_evaluation.mcp_server"],
        )

        async def inspect():
            transport = mcp.stdio_client(server, errlog=sys.stderr)
            async with mcp.Client(transport, read_timeout_seconds=20.0) as client:
                tools = await client.list_tools()
                resources = await client.list_resources()
                result = await client.call_tool("search_requirements", {
                    "dataset": "beijing_pm25", "query": "missing pm25", "limit": 1,
                })

            self.assertEqual({tool.name for tool in tools.tools}, {"search_requirements"})
            self.assertEqual({str(item.uri) for item in resources.resources}, {ALERT_CONTRACT, TRIAGE_CONTRACT})
            rules = result.structured_content["requirements"]
            self.assertEqual([rule["id"] for rule in rules], ["AIR-MISSING-001"])
            self.assertNotIn("expected", rules[0])

        asyncio.run(inspect())

    def test_live_prompt_context_retrieves_a_rule_and_contract_over_mcp(self):
        case = missing_reading_case()

        context = asyncio.run(retrieve_grounding({case["id"]: case["alert"]}))[case["id"]]
        prompt = grounded_prompt(context, "candidate")

        assert context["alert_schema"]["$id"] == ALERT_CONTRACT
        assert context["response_schema"]["$id"] == TRIAGE_CONTRACT
        assert context["requirement"]["id"] == "AIR-MISSING-001"
        assert "AIR-MISSING-001" in prompt
        assert "r000001" not in prompt
        reply = {**case["expected"], "reason": "One row has a null measurement."}
        assert validate_response(json.dumps(reply), case, schema=context["response_schema"]) == []
