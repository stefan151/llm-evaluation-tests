import asyncio
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mcp
import pytest

from eval_examples import inventory_example
from llm_evaluation.mcp_server import create_server
from llm_evaluation.rag import grounded_prompt, retrieve_grounding
from llm_evaluation.requirements import ALERT_CONTRACT, TRIAGE_CONTRACT, read_contract, search_requirements
from llm_evaluation.validator import validate_response


@pytest.mark.integration
class GroundingTests(unittest.TestCase):
    def test_retrieval_prioritizes_the_rule_for_the_selected_dataset(self):
        _, generic = inventory_example()
        specific = {**generic, "id": "WAREHOUSE-QUANTITY", "dataset": "warehouse"}
        unrelated = {**generic, "id": "BRANCH-QUANTITY", "dataset": "branch"}
        hits = search_requirements([generic, specific, unrelated], "warehouse", "missing quantity")
        self.assertEqual([hit["id"] for hit in hits], [specific["id"], generic["id"]])

    def test_unrelated_query_returns_no_requirements(self):
        _, rule = inventory_example()
        self.assertEqual(search_requirements([rule], "warehouse", "invoices"), [])

    def test_grounded_case_rejects_a_rule_citation_from_another_dataset(self):
        case, _ = inventory_example()
        reply = {**case["expected"], "reason": "Two rows have null quantities."}
        assert validate_response(json.dumps(reply), case, schema=read_contract(TRIAGE_CONTRACT)) == []

        reply["requirement_id"] = "BRANCH-QUANTITY"
        assert validate_response(json.dumps(reply), case, schema=read_contract(TRIAGE_CONTRACT)) == [
            "requirement citation: expected 'ITEM-COUNT-REQUIRED', got 'BRANCH-QUANTITY'"
        ]

    def test_mcp_search_recovers_after_invalid_limits_in_the_same_session(self):
        case, rule = inventory_example()
        query = {"dataset": case["alert"]["dataset"], "query": "missing quantity"}

        async def exercise_search():
            async with mcp.Client(create_server([rule])) as client:
                for limit in (0, 6):
                    result = await client.call_tool("search_requirements", {**query, "limit": limit})
                    self.assertTrue(result.is_error)

                retry = await client.call_tool("search_requirements", {**query, "limit": 1})
                self.assertFalse(retry.is_error)
                hits = retry.structured_content["requirements"]
                self.assertEqual([hit["id"] for hit in hits], [rule["id"]])

        asyncio.run(exercise_search())

    def test_mcp_exposes_requirements_and_contracts(self):
        case, rule = inventory_example()

        async def inspect(rules_path):
            server = mcp.StdioServerParameters(
                command=sys.executable,
                args=["-m", "llm_evaluation.mcp_server", "--rules", str(rules_path)],
            )
            transport = mcp.stdio_client(server, errlog=sys.stderr)
            async with mcp.Client(transport, read_timeout_seconds=20.0) as client:
                tools = await client.list_tools()
                resources = await client.list_resources()
                result = await client.call_tool("search_requirements", {
                    "dataset": case["alert"]["dataset"], "query": "missing quantity", "limit": 1,
                })

            self.assertEqual({tool.name for tool in tools.tools}, {"search_requirements"})
            self.assertEqual({str(item.uri) for item in resources.resources}, {ALERT_CONTRACT, TRIAGE_CONTRACT})
            rules = result.structured_content["requirements"]
            self.assertEqual([hit["id"] for hit in rules], [rule["id"]])
            self.assertNotIn("expected", rules[0])

        with TemporaryDirectory() as directory:
            rules_path = Path(directory) / "rules.json"
            rules_path.write_text(json.dumps([rule]), encoding="utf-8")
            asyncio.run(inspect(rules_path))

    def test_live_prompt_context_retrieves_a_rule_and_contract_over_mcp(self):
        case, rule = inventory_example()
        with TemporaryDirectory() as directory:
            rules_path = Path(directory) / "rules.json"
            rules_path.write_text(json.dumps([rule]), encoding="utf-8")
            context = asyncio.run(retrieve_grounding({case["id"]: case["alert"]}, rules_path))[case["id"]]
        prompt = grounded_prompt(context, "candidate")

        assert context["alert_schema"]["$id"] == ALERT_CONTRACT
        assert context["response_schema"]["$id"] == TRIAGE_CONTRACT
        assert context["requirement"]["id"] == rule["id"]
        assert rule["id"] in prompt
        assert "test-item-01" not in prompt
        assert "Each row begins with a record ID" in grounded_prompt(context, "baseline", full_table=True)
        assert "Each row begins with a record ID" in grounded_prompt(context, "candidate", full_table=True)
        reply = {**case["expected"], "reason": "Two rows have null quantities."}
        assert validate_response(json.dumps(reply), case, schema=context["response_schema"]) == []
