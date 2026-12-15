"""Automated UI & navigation tests for the ExoSignal Streamlit dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.testing.v1 import AppTest

from app.main import PAGES


def test_dashboard_renders_all_pages_without_errors() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app/main.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Overview page raised exception: {at.exception}"
    assert len(at.metric) >= 4, "Expected 4 top KPI metrics on overview page"
    assert "4,134" in at.metric[0].value, f"Unexpected cadence metric: {at.metric[0].value}"

    # Step through every sidebar radio navigation option
    for page_label in PAGES:
        at.sidebar.radio(key="nav_page").set_value(page_label).run()
        assert not at.exception, f"Page '{page_label}' raised exception: {at.exception}"


if __name__ == "__main__":
    test_dashboard_renders_all_pages_without_errors()
    print("ALL STREAMLIT DASHBOARD APPTEST NAVIGATION CHECKS PASSED!")
