"""Presentation-layer regression checks for Phase 08."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def test_root_streamlit_theme_is_consistently_light() -> None:
    config = (ROOT / ".streamlit/config.toml").read_text(encoding="utf-8")
    for setting in (
        'base = "light"', 'primaryColor = "#2563EB"',
        'backgroundColor = "#F8FAFC"', 'secondaryBackgroundColor = "#FFFFFF"',
        'textColor = "#0F172A"',
    ):
        assert setting in config
    assert "#FF4B4B" not in config and 'base = "dark"' not in config


def test_css_has_accessible_tokens_and_mobile_breakpoint() -> None:
    app = (ROOT / "web/app.py").read_text(encoding="utf-8")
    for token in ("#2563EB", "#0F172A", "#64748B", "#F8FAFC", "#FFFFFF", "#E2E8F0"):
        assert token in app
    assert "@media (max-width: 768px)" in app
    assert "overflow:auto" in app
    assert "stDecoration" in app


def test_all_pages_render_after_remediation() -> None:
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=30).run()
    for page in (
        "Overview", "Dataset Explorer", "Model Comparison", "Model Modification",
        "Prediction", "Explainable AI", "About Research",
    ):
        app.radio[0].set_value(page).run()
        assert not app.exception


def test_research_copy_has_current_provenance_and_no_pending_integration() -> None:
    source = (ROOT / "web/app.py").read_text(encoding="utf-8")
    assert "awaiting revised artifacts" not in source
    assert "Nabil" in source and "Dimas" in source
    assert "10.1038/s41598-025-12353-4" in source
    assert "127 duplicate rows" in source
    assert "repeated test analysis" in source
    assert "standalone SVR remains better" in source


def test_integration_manifest_remains_pass() -> None:
    manifest = json.loads(
        (ROOT / "results/phase06/integration_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "PASS"
    assert manifest["datasets"]["dataset1"]["status"] == "integrated"
    assert manifest["datasets"]["dataset2"]["status"] == "integrated"


def test_all_original_nabil_figures_are_present_and_referenced() -> None:
    provenance = json.loads(
        (ROOT / "results/phase06/nabil_original/provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["source_sha256"] == "a85b8277f7f9c647ed46dfffb38a7bc5a985e8ab1666a9d19e6bacdf0ac682d5"
    assert len(provenance["figures"]) == 13
    source = (ROOT / "web/app.py").read_text(encoding="utf-8")
    for name in provenance["figures"]:
        path = ROOT / "results/phase06/nabil_original/figures" / name
        assert path.is_file() and path.stat().st_size > 10_000
        stem = name.removesuffix(".png").replace("_selected", "")
        assert stem in source
    assert "This is a separate compatibility reproduction" not in source
