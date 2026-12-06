"""Serve public dataset checks and their reference documents over local MCP."""

import argparse
import json
from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from data_quality_checks.public_data import scan_dataset as scan_public_dataset

from llm_alert_workflow.knowledge import (
    ALERT_CONTRACT,
    TRIAGE_CONTRACT,
    read_contract,
    search_requirements as search_catalog,
)


def create_server(data_dir: Path) -> MCPServer:
    server = MCPServer("Data Quality Knowledge", version="1.0.0", log_level="WARNING")
    read_only = ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    )

    @server.tool(annotations=read_only)
    def search_requirements(dataset: str, query: str, limit: int = 2) -> dict[str, Any]:
        """Find quality rules for bike_hourly or beijing_pm25 by dataset and keywords."""
        return {"requirements": search_catalog(dataset, query, limit)}

    @server.tool(annotations=read_only)
    def scan_dataset(dataset: str) -> dict[str, Any]:
        """Run the configured rules on a downloaded dataset and return counts and bounded alerts."""
        scan = scan_public_dataset(data_dir, dataset)
        return {
            "dataset": dataset,
            "source": scan["source"],
            "rows_scanned": scan["rows_scanned"],
            "affected_rows_by_requirement": {
                rule: finding["affected_rows"] for rule, finding in scan["findings"].items()
            },
            "alerts": list(scan["alerts"].values()),
        }

    @server.resource(ALERT_CONTRACT, mime_type="application/json")
    def alert_contract() -> str:
        """JSON Schema for an evidence excerpt provided to the model."""
        return json.dumps(read_contract(ALERT_CONTRACT))

    @server.resource(TRIAGE_CONTRACT, mime_type="application/json")
    def triage_contract() -> str:
        """JSON Schema for a triage reply that cites its requirement."""
        return json.dumps(read_contract(TRIAGE_CONTRACT))

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("reports/public"))
    create_server(parser.parse_args().data_dir.resolve()).run(transport="stdio")


if __name__ == "__main__":
    main()
