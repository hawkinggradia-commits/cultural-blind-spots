"""
tests/test_app_logic.py
Comprehensive headless smoke test & audit suite for the Cultural Blind Spots
Cross-Lingual Semantic Drift Research Lab (Streamlit Community Cloud 1 GB RAM tier).

Verifies:
  1. JSON integrity & zero None / NaN / Inf values across all data/*.json files
  2. All 9 Indian languages, 5 categories (incl. Ecological & Seasonal Wisdom), & controls
  3. Exact mathematical equations (Three-Way Triangle Drift, angle, L2 unit norms, baseline 0.8379)
  4. All 9 Universal Cultural Bridges, 10 proverbs, 12 kinship terms, 13 harms & all exports
  5. @st.cache_data coverage, zero PyTorch imports in web runtime, memory budget (<200 MB),
     and graceful handling of empty / None / huge / emoji user inputs
  6. WCAG 2.1 AA+ contrast, colorblind-safe tokens, mobile CSS grids & 8-script Indic fonts
  7. Headless Streamlit AppTest boot across all 9 tabs, Low-Bandwidth Mode & 4 UI languages

Runnable via:
    python tests/test_app_logic.py
or:
    pytest tests/test_app_logic.py
"""

from __future__ import annotations

import ast
import json
import math
import sys
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_LANGUAGES = {
    "Kannada",
    "Hindi",
    "Tamil",
    "Telugu",
    "Marathi",
    "Bengali",
    "Malayalam",
    "Gujarati",
    "Punjabi",
}


def _scan_nulls_and_nans(obj: Any, path: str = "") -> list[str]:
    issues: list[str] = []
    if obj is None:
        issues.append(f"None at {path}")
    elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        issues.append(f"NaN/Inf at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(_scan_nulls_and_nans(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            issues.extend(_scan_nulls_and_nans(v, f"{path}[{i}]"))
    return issues


def _srgb_to_lin(c: int) -> float:
    x = c / 255.0
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def _contrast_ratio(fg: str, bg: str) -> float:
    def _lum(h: str) -> float:
        hx = h.lstrip("#")
        return (
            0.2126 * _srgb_to_lin(int(hx[0:2], 16))
            + 0.7152 * _srgb_to_lin(int(hx[2:4], 16))
            + 0.0722 * _srgb_to_lin(int(hx[4:6], 16))
        )

    l1, l2 = _lum(fg), _lum(bg)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def test_json_integrity_and_zero_nulls() -> None:
    data_dir = ROOT / "data"
    json_files = sorted(data_dir.glob("*.json"))
    expected_files = {
        "indic_cultural_benchmarks.json",
        "cultural_bridges.json",
        "high_stakes_harms.json",
        "proverb_bridges.json",
        "kinship_nuances.json",
        "cultural_lens_quiz.json",
    }
    found_names = {p.name for p in json_files}
    assert expected_files.issubset(found_names), f"Missing JSON files: {expected_files - found_names}"

    for jf in json_files:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        issues = _scan_nulls_and_nans(payload, jf.name)
        assert not issues, f"Found nulls/NaNs in {jf.name}: {issues[:5]}"
    print(f"[PASS] test_json_integrity_and_zero_nulls ({len(json_files)} JSON files clean)")


def test_all_9_languages_and_categories() -> None:
    import indic_lab_engine as ile

    data = ile.load_benchmarks()
    assert set(data["languages"]) == EXPECTED_LANGUAGES
    assert "Ecological & Seasonal Wisdom" in data["categories"]
    assert len(data["concepts"]) == 34
    assert len(data["controls"]) == 9

    concept_langs = {c["language"] for c in data["concepts"]}
    control_langs = {c["language"] for c in data["controls"]}
    assert concept_langs == EXPECTED_LANGUAGES
    assert control_langs == EXPECTED_LANGUAGES

    eco = [c for c in data["concepts"] if c["category"] == "Ecological & Seasonal Wisdom"]
    assert len(eco) == 12
    assert {c["language"] for c in eco} == EXPECTED_LANGUAGES
    for c in eco:
        assert c.get("ecological_domain")
        assert c.get("tek_erosion")
    print("[PASS] test_all_9_languages_and_categories (9 langs, 5 cats, 34 concepts, 9 controls)")


def test_mathematical_accuracy_and_statistical_rigor() -> None:
    import indic_lab_engine as ile

    data = ile.load_benchmarks()
    assert data["summary_metrics"]["baseline_mean_drift"] == 0.8379

    # Recompute exact triangle drift, angle, and vector L2 norms across all items & models
    mono_drifts: list[float] = []
    for item in [*data["concepts"], *data["controls"]]:
        for m_key, m in item["models"].items():
            s_oe = float(m["sim_orig_en"])
            s_ob = float(m["sim_orig_back"])
            expected_drift = 1.0 - (s_oe + s_ob) / 2.0
            expected_deg = math.degrees(math.acos(max(-1.0, min(1.0, s_oe))))
            assert abs(expected_drift - float(m["triangle_drift"])) < 1e-3
            assert abs(expected_deg - float(m["angular_shift_deg"])) < 0.25

            vec = np.asarray(m["vector"], dtype=np.float64)
            assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-2

            if m_key == "all-MiniLM-L6-v2" and item["category"] != "Literal Controls":
                mono_drifts.append(float(m["triangle_drift"]))

    assert round(float(np.mean(mono_drifts)), 4) == 0.8379

    # Statistical rigor, category summary, and PCA projections must contain zero NaNs
    rigor = ile.compute_statistical_rigor_tables(None, include_controls=False)
    assert not rigor["model_df"].isna().any().any()
    assert len(rigor["model_df"]) == 3
    for m_key in data["models"]:
        assert not rigor["lang_dfs"][m_key].isna().any().any()
        assert len(rigor["lang_dfs"][m_key]) == 9
        pca = ile.compute_atlas_pca(m_key)
        assert not pca["df"][["x", "y", "drift", "angular_deg"]].isna().any().any()

    cat_df = ile.compute_category_drift_summary()
    assert not cat_df.isna().any().any()
    assert len(cat_df) == 5
    print("[PASS] test_mathematical_accuracy_and_statistical_rigor (baseline=0.8379, L2 norms & zero NaNs)")


def test_all_cultural_bridges_proverbs_kinship_and_harms() -> None:
    import indic_lab_engine as ile

    bridges = ile.load_cultural_bridges()["bridges"]
    assert len(bridges) == 9
    assert {b["indian_language"] for b in bridges} == EXPECTED_LANGUAGES
    sib_count = 0
    for b in bridges:
        assert len(b["soul_siblings"]) == 3
        for s in b["soul_siblings"]:
            assert 0.80 <= float(s["resonance"]) <= 1.00
            sib_count += 1
    assert sib_count == 27

    proverbs = ile.load_proverb_bridges()["proverbs"]
    assert len(proverbs) == 10

    kinship = ile.load_kinship_nuances()["items"]
    assert len(kinship) == 12

    harms = ile.load_high_stakes_harms()["cases"]
    assert len(harms) == 10

    quiz = ile.load_cultural_lens_quiz()["questions"]
    assert len(quiz) == 3

    # Verify all export builders produce non-empty valid payloads with zero NaNs
    for m_key in ile.load_benchmarks()["models"]:
        csv_b, json_b, df = ile.build_export_payloads(m_key)
        assert len(csv_b) > 200 and len(json_b) > 200 and not df.isna().any().any()

    b_csv, b_json, b_df = ile.build_bridges_export_payloads()
    assert len(b_csv) > 200 and len(b_json) > 200 and not b_df.isna().any().any()

    p_csv, p_json = ile.build_proverbs_export_payloads()
    assert len(p_csv) > 200 and len(p_json) > 200

    k_df, k_csv, k_json = ile.build_kinship_dataframe_and_exports()
    assert len(k_csv) > 200 and len(k_json) > 200 and not k_df.isna().any().any()

    h_csv, h_md = ile.build_harms_export_payloads()
    assert len(h_csv) > 200 and len(h_md) > 200

    brief_html, brief_md = ile.build_one_page_research_brief()
    assert b"0.8379" in brief_html and b"0.8379" in brief_md

    card_md = ile.build_dataset_card_markdown()
    assert b"license: mit" in card_md and b"North Karnataka" in card_md
    print("[PASS] test_all_cultural_bridges_proverbs_kinship_and_harms (9 bridges/27 siblings, all exports OK)")


def test_caching_memory_budget_and_graceful_inputs() -> None:
    import indic_lab_engine as ile

    # AST audit: every load_* function uses @st.cache_data; zero torch imports in web runtime
    engine_tree = ast.parse((ROOT / "indic_lab_engine.py").read_text(encoding="utf-8"))
    for node in engine_tree.body:
        if isinstance(node, ast.FunctionDef) and (
            node.name.startswith("load_") or node.name == "build_kinship_dataframe_and_exports"
        ):
            decs = [ast.unparse(d) for d in node.decorator_list]
            assert any("cache_data" in d for d in decs), f"{node.name} missing @st.cache_data: {decs}"

    # Also verify every load_* function in drift_auditor.py uses @st.cache_data (zero @st.cache_resource)
    auditor_tree = ast.parse((ROOT / "drift_auditor.py").read_text(encoding="utf-8"))
    for node in auditor_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("load_"):
            decs = [ast.unparse(d) for d in node.decorator_list]
            assert any("cache_data" in d for d in decs), f"drift_auditor.{node.name} missing @st.cache_data: {decs}"
            assert not any("cache_resource" in d for d in decs), f"drift_auditor.{node.name} still uses @st.cache_resource"

    import drift_auditor as da
    proj = da.load_fallback_projector()
    assert proj["dim"] > 0 and "vectorizer" in proj and "ref_tfidf" in proj

    forbidden = {"torch", "transformers", "sentence_transformers"}
    for fname in ["app.py", "streamlit_app.py", "indic_lab_engine.py", "low_bandwidth_views.py", "ui_translations.py"]:
        tree = ast.parse((ROOT / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"Forbidden import {a.name} in {fname}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"Forbidden import {node.module} in {fname}"

    # Stress-test interactive handlers with edge-case / huge inputs
    for en_in, in_in in [("", ""), ("   ", "   "), (None, None), ("a" * 20000, "ಅ" * 20000), ("🌿😀", "ನಮಸ್ಕಾರ 🌍")]:
        diag = ile.analyze_custom_tokenization(en_in, in_in)  # type: ignore[arg-type]
        assert 0.0 <= diag["drift_risk"] <= 1.0
        prompt = ile.build_custom_safe_prompt("Rural Healthcare", en_in, in_in)  # type: ignore[arg-type]
        assert isinstance(prompt, str) and len(prompt) < 6000
        bundle = ile.build_community_preservation_bundle(in_in, en_in, "", "", "")  # type: ignore[arg-type]
        assert bundle["svg_bytes"].startswith(b"<?xml")

    # Heap memory budget check (must stay comfortably under 1024 MB free tier)
    tracemalloc.start()
    ile.load_benchmarks()
    ile.load_cultural_bridges()
    ile.load_high_stakes_harms()
    ile.load_proverb_bridges()
    ile.load_kinship_nuances()
    ile.load_cultural_lens_quiz()
    ile.build_one_page_research_brief()
    ile.compute_statistical_rigor_tables()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak / (1024 * 1024)
    assert peak_mb < 200.0, f"Peak memory too high: {peak_mb:.2f} MB"
    print(f"[PASS] test_caching_memory_budget_and_graceful_inputs (peak heap={peak_mb:.2f} MB << 1024 MB)")


def test_wcag_contrast_colorblind_and_indic_fonts() -> None:
    pairs = [
        ("#18181B", "#FAF9F6"),
        ("#44403C", "#FAF9F6"),
        ("#57534E", "#FAF9F6"),
        ("#57534E", "#FFFFFF"),
        ("#57534E", "#F5F5F4"),
        ("#C2410C", "#FFFFFF"),
        ("#C2410C", "#FFF7ED"),
        ("#0F766E", "#FFFFFF"),
        ("#0F766E", "#F0FDFA"),
        ("#B45309", "#FFFFFF"),
        ("#0C4A6E", "#F0F9FF"),
        ("#6D28D9", "#FFFFFF"),
    ]
    for fg, bg in pairs:
        assert _contrast_ratio(fg, bg) >= 4.5, f"Contrast fail {fg} on {bg}"

    app_src = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    lite_src = (ROOT / "low_bandwidth_views.py").read_text(encoding="utf-8")
    for banned in ["#15803D", "#78716C", "#A8A29E", "grid-template-columns:repeat(3", "font-family: 'Newsreader', Georgia, serif;"]:
        assert banned not in app_src, f"Banned token '{banned}' in streamlit_app.py"
        assert banned not in lite_src, f"Banned token '{banned}' in low_bandwidth_views.py"

    for script in ["Kannada", "Devanagari", "Tamil", "Telugu", "Bengali", "Malayalam", "Gujarati", "Gurmukhi"]:
        assert f"Noto Sans {script}" in app_src
    print("[PASS] test_wcag_contrast_colorblind_and_indic_fonts (AA+, colorblind-safe, 8 Indic scripts)")


def test_headless_streamlit_app_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Boot exception: {at.exception}"
    assert len(at.tabs) == 9

    at.toggle(key="low_bandwidth_mode").set_value(True).run()
    assert not at.exception

    for lg in ["kn", "hi", "ta", "en"]:
        at.radio(key="ui_lang").set_value(lg).run()
        assert not at.exception

    print("[PASS] test_headless_streamlit_app_smoke (9 tabs, Low-Bandwidth, EN/KN/HI/TA clean)")


def test_readme_research_repository_structure() -> None:
    readme_path = ROOT / "README.md"
    assert readme_path.exists(), "README.md missing"
    text = readme_path.read_text(encoding="utf-8")
    assert len(text) > 2000, "README.md unexpectedly short"

    required_tokens = [
        "https://cultural-blind09-spots.streamlit.app",
        "https://github.com/hawkinggradia-commits/cultural-blind-spots",
        "Preserving cultural dignity and bridging languages in multilingual AI",
        "0.8379",
        "Kannada",
        "Hindi",
        "Tamil",
        "Telugu",
        "Marathi",
        "Bengali",
        "Malayalam",
        "Gujarati",
        "Punjabi",
        "Real-World Social Impact",
        "How to Contribute Your Mother Tongue",
        "Reproducing Results Locally",
        "Citation (BibTeX)",
        "@misc{hadimani2026culturalblindspots",
    ]
    for tok in required_tokens:
        assert tok in text, f"Missing required README content: {tok}"
    print("[PASS] test_readme_research_repository_structure (badges, mission, 9 languages, sections, BibTeX OK)")


def main() -> int:
    tests = [
        test_json_integrity_and_zero_nulls,
        test_all_9_languages_and_categories,
        test_mathematical_accuracy_and_statistical_rigor,
        test_all_cultural_bridges_proverbs_kinship_and_harms,
        test_caching_memory_budget_and_graceful_inputs,
        test_wcag_contrast_colorblind_and_indic_fonts,
        test_headless_streamlit_app_smoke,
        test_readme_research_repository_structure,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} SMOKE & AUDIT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
