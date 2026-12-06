"""Serve the requirements and JSON contracts used by the evals over MCP."""

import json
from typing import Any

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from llm_evaluation.requirements import (
    ALERT_CONTRACT,
    TRIAGE_CONTRACT,
    read_contract,
    search_requirements as search_catalog,
)


def create_server() -> MCPServer:
    server = MCPServer("Data Quality Knowledge", version="1.0.0", log_level="WARNING")
    read_only = ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    )

    @server.tool(annotations=read_only)
    def search_requirements(dataset: str, query: str, limit: int = 2) -> dict[str, Any]:
        """Find quality rules for bike_hourly or beijing_pm25 by dataset and keywords."""
        return {"requirements": search_catalog(dataset, query, limit)}

    @server.resource(ALERT_CONTRACT, mime_type="application/json")
    def alert_contract() -> str:
        """JSON Schema for an evidence excerpt provided to the model."""
        return json.dumps(read_contract(ALERT_CONTRACT))

    @server.resource(TRIAGE_CONTRACT, mime_type="application/json")
    def triage_contract() -> str:
        """JSON Schema for a triage reply that cites its requirement."""
        return json.dumps(read_contract(TRIAGE_CONTRACT))

    return server


if __name__ == "__main__":
    create_server().run(transport="stdio")
