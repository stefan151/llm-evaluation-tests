import os

import pytest

from llm_evaluation.__main__ import main


@pytest.mark.live
def test_live_scan_returns_a_model_reply(tmp_path):
    if not all(os.getenv(name) for name in ("AI_MODEL", "AI_API_KEY", "AI_BASE_URL")):
        pytest.skip("Set AI_MODEL, AI_API_KEY, and AI_BASE_URL to run the live test")
    dataset = tmp_path / "inventory.csv"
    dataset.write_text("sku,quantity\nA,2\nB,\n", encoding="utf-8")
    reports = tmp_path / "reports"
    assert main(["scan", "--dataset", str(dataset), "--layer", "profile", "--report-dir", str(reports)]) in (0, 1)
    assert len(list(reports.glob("*/report.json"))) == 1
