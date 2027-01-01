"""Serve the requirements and JSON contracts used by the evals over MCP."""

import argparse
import json
from pathlib import Path
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from llm_evaluation.requirements import (
    ALERT_CONTRACT,
    TRIAGE_CONTRACT,
    load_requirements,
    read_contract,
    search_requirements as search_catalog,
)


def create_server(catalog: list[dict], *, agent_inventory: bool = False) -> MCPServer:
    server = MCPServer("Data Quality Knowledge", version="1.0.0", log_level="WARNING")
    read_only = ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    )

    @server.tool(annotations=read_only)
    def search_requirements(
        dataset: str,
        query: str,
        limit: Literal[1, 2, 3, 4, 5] = 2,
        check: str | None = None,
        field: str | None = None,
    ) -> dict[str, Any]:
        """Find supplied quality rules by dataset and keywords."""
        return {"requirements": search_catalog(catalog, dataset, query, limit, check=check, field=field)}

    @server.resource(ALERT_CONTRACT, mime_type="application/json")
    def alert_contract() -> str:
        """JSON Schema for an evidence excerpt provided to the model."""
        return json.dumps(read_contract(ALERT_CONTRACT))

    @server.resource(TRIAGE_CONTRACT, mime_type="application/json")
    def triage_contract() -> str:
        """JSON Schema for a triage reply that cites its requirement."""
        return json.dumps(read_contract(TRIAGE_CONTRACT))

    if agent_inventory:
        from llm_evaluation.agent_data import inventory_payload

        @server.tool(annotations=read_only)
        def read_inventory(dataset: str, source: Literal["primary", "backup"]) -> dict[str, Any]:
            """Read a synthetic inventory from the selected source."""
            try:
                return inventory_payload(dataset, source)
            except ValueError as error:
                raise ToolError(str(error)) from error

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, required=True, help="Read the runtime rule catalog from JSON")
    parser.add_argument("--agent-inventory", action="store_true", help="Expose the synthetic inventory tool")
    args = parser.parse_args()
    try:
        catalog = load_requirements(args.rules)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    create_server(catalog, agent_inventory=args.agent_inventory).run(transport="stdio")


if __name__ == "__main__":
    main()
