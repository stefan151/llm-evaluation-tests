"""Retrieve model context through MCP and render requirement-grounded prompts."""

import json
import sys
from pathlib import Path

from llm_evaluation.requirements import ALERT_CONTRACT, TRIAGE_CONTRACT


async def retrieve_grounding(alerts: dict[str, dict], rules_path: Path) -> dict[str, dict]:
    """Read both schemas once from the local MCP server and find a rule for each alert.

    The result is keyed by alert ID so the runner can look up the context it needs.
    """
    from jsonschema import Draft202012Validator, ValidationError
    from mcp import Client, StdioServerParameters, stdio_client

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "llm_evaluation.mcp_server", "--rules", str(rules_path.resolve())],
    )
    contexts = {}
    transport = stdio_client(server, errlog=sys.stderr)
    input_error = None
    async with Client(transport, read_timeout_seconds=20.0) as client:
        schemas = {}
        for uri in (ALERT_CONTRACT, TRIAGE_CONTRACT):
            result = await client.read_resource(uri)
            schema = json.loads(result.contents[0].text)
            if schema.get("$id") != uri:
                raise ValueError(f"MCP returned a different contract for {uri}.")
            Draft202012Validator.check_schema(schema)
            schemas[uri] = schema

        alert_validator = Draft202012Validator(schemas[ALERT_CONTRACT])
        try:
            for alert_id, alert in alerts.items():
                alert_validator.validate(alert)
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
        except (ValueError, ValidationError) as error:
            # Let the transport close before reporting errors in caller-supplied inputs.
            input_error = error
    if input_error is not None:
        raise input_error
    return contexts


def grounded_prompt(context: dict, variant: str) -> str:
    """Build the model's instructions from the retrieved rule and reply schema."""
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

    source = {key: requirement[key] for key in ("id", "dataset", "title", "text", "source") if key in requirement}
    return (
        prompt
        + "Retrieved requirement:\n" + json.dumps(source, ensure_ascii=False)
        + "\nResponse schema:\n" + json.dumps(context["response_schema"], ensure_ascii=False)
    )
