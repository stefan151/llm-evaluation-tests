"""Retrieve model context through MCP and render requirement-grounded prompts."""

import json
import sys

from llm_alert_workflow.knowledge import ALERT_CONTRACT, TRIAGE_CONTRACT


async def retrieve_grounding(alerts: dict[str, dict]) -> dict[str, dict]:
    """Read the contracts once, then find a rule for each alert."""
    from jsonschema import Draft202012Validator
    from mcp import Client, StdioServerParameters, stdio_client

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "llm_alert_workflow.mcp_server"],
    )
    contexts = {}
    transport = stdio_client(server, errlog=sys.stderr)
    async with Client(transport, read_timeout_seconds=20.0) as client:
        schemas = {}
        for uri in (ALERT_CONTRACT, TRIAGE_CONTRACT):
            result = await client.read_resource(uri)
            schema = json.loads(result.contents[0].text)
            if schema.get("$id") != uri:
                raise ValueError(f"MCP returned a different contract for {uri}.")
            Draft202012Validator.check_schema(schema)
            schemas[uri] = schema

        for alert_id, alert in alerts.items():
            Draft202012Validator(schemas[ALERT_CONTRACT]).validate(alert)
            result = await client.call_tool("search_requirements", {
                "dataset": alert["dataset"],
                "query": f"{alert['check']} {alert['field']}",
                "limit": 1,
            })
            if result.is_error:
                raise ValueError(f"MCP requirement search failed for {alert_id}.")
            hits = (result.structured_content or {}).get("requirements", [])
            if not hits:
                raise ValueError(f"No matching requirement for {alert_id}.")

            contexts[alert_id] = {
                "requirement": hits[0],
                "alert_schema": schemas[ALERT_CONTRACT],
                "response_schema": schemas[TRIAGE_CONTRACT],
            }
    return contexts


def grounded_prompt(context: dict, variant: str) -> str:
    requirement = context["requirement"]
    prompt = (
        "Assess the supplied alert using the retrieved requirement below. "
        "Apply it to the visible rows. Return only a JSON object matching the response schema. "
        "Cite the requirement by its ID, and cite all visible affected record IDs for high or medium. "
        "For low or insufficient_evidence, return an empty evidence_ids array. "
        "Use high for two or more affected rows, medium for exactly one, low for established zero, "
        "and insufficient_evidence when the alert cannot establish severity.\n"
    )
    if variant == "candidate":
        prompt += (
            "For an excerpt, use insufficient_evidence unless the visible rows already establish high. "
            "If you abstain, set severity to insufficient_evidence. "
            "Start the reply with { and end with }. Omit Markdown fences.\n"
        )

    source = {key: requirement[key] for key in ("id", "dataset", "title", "text", "source")}
    return (
        prompt
        + "Retrieved requirement:\n" + json.dumps(source, ensure_ascii=False)
        + "\nResponse schema:\n" + json.dumps(context["response_schema"], ensure_ascii=False)
    )
