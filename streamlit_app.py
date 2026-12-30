"""
streamlit_app.py — Cross-Lingual Semantic Drift Research Lab
Warm editorial "Distill.pub" interactive NLP research tool by Somesh Santosh Hadimani.
Evaluates semantic drift, multi-hop translation decay, cultural context anchor repair,
and Indic tokenization tax across 9 Indian languages — zero PyTorch, zero API keys,
zero login walls, <2s boot on Streamlit Community Cloud.
"""

from __future__ import annotations

import html
import inspect
import math
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from indic_lab_engine import (
    analyze_custom_tokenization,
    build_bridges_export_payloads,
    build_community_preservation_bundle,
    build_custom_safe_prompt,
    build_export_payloads,
    build_guardrail_kit,
    build_harms_export_payloads,
    build_kinship_dataframe_and_exports,
    build_proverbs_export_payloads,
    compute_atlas_pca,
    compute_language_category_heatmap,
    load_benchmarks,
    load_cultural_bridges,
    load_high_stakes_harms,
    load_kinship_nuances,
    load_proverb_bridges,
)
from low_bandwidth_views import (
    lite_bridge_html,
    lite_harm_html,
    lite_heatmap_html,
    lite_kinship_drift_html,
    lite_pca_html,
    lite_proverb_drift_html,
    lite_radar_html,
    lite_retention_html,
    lite_telephone_html,
    lite_triangle_svg,
)
from ui_translations import UI_LANGUAGES, t

st.set_page_config(
    page_title="Cultural Blind Spots · Cross-Lingual Semantic Drift Lab",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _fw(fn) -> dict:
    """Version-safe full-width kwarg (zero deprecation warnings on Streamlit 1.69+)."""
    params = inspect.signature(fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


# ── Distill.pub Warm Archival Paper CSS ──────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;0,6..72,700;1,6..72,400&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Noto+Sans+Kannada:wght@400;600&family=Noto+Sans+Devanagari:wght@400;600&family=Noto+Sans+Tamil:wght@400;600&family=Noto+Sans+Telugu:wght@400;600&family=Noto+Sans+Bengali:wght@400;600&family=Noto+Sans+Malayalam:wght@400;600&family=Noto+Sans+Gujarati:wght@400;600&family=Noto+Sans+Gurmukhi:wght@400;600&family=Noto+Sans+JP:wght@400;600&family=Noto+Sans+KR:wght@400;600&family=Noto+Sans+Arabic:wght@400;600&display=swap');

:root {
    --paper: #FAF9F6;
    --card: #FFFFFF;
    --border: #E7E5E4;
    --border-strong: #D6D3D1;
    --ink: #18181B;
    --ink-soft: #44403C;
    --ink-muted: #78716C;
    --drift: #C2410C;
    --drift-soft: #FFF7ED;
    --drift-border: #FDBA74;
    --preserve: #0F766E;
    --preserve-soft: #F0FDFA;
    --preserve-border: #99F6E4;
    --amber: #B45309;
}

/* Hide default Streamlit chrome */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stDecoration"] { display: none; }
.stAppDeployButton { display: none; }

.stApp {
    background-color: var(--paper);
    color: var(--ink);
}

html, body, [class*="css"] {
    font-family: 'Inter', 'Noto Sans Kannada', 'Noto Sans Devanagari', 'Noto Sans Tamil',
                 'Noto Sans Telugu', 'Noto Sans Bengali', 'Noto Sans Malayalam',
                 'Noto Sans Gujarati', 'Noto Sans Gurmukhi', 'Noto Sans JP',
                 'Noto Sans KR', 'Noto Sans Arabic', sans-serif;
    color: var(--ink);
}

.block-container {
    max-width: 1180px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

/* Editorial Masthead */
.masthead {
    background: var(--card);
    border: 1px solid var(--border);
    border-top: 3px solid var(--ink);
    border-radius: 10px;
    padding: 2rem 2.25rem 1.7rem 2.25rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 2px 10px rgba(24, 24, 27, 0.03);
}
.meta-ribbon {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.6rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink-muted);
    padding-bottom: 0.85rem;
    margin-bottom: 0.95rem;
    border-bottom: 1px solid var(--border);
}
.status-dot {
    color: var(--preserve);
    font-weight: 600;
}
.masthead h1 {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2.55rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.12;
    color: var(--ink);
    margin: 0 0 0.55rem 0;
}
.masthead-deck {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.16rem;
    line-height: 1.5;
    color: var(--ink-soft);
    max-width: 880px;
    margin: 0 0 1.1rem 0;
}
.author-note {
    background: var(--paper);
    border-left: 3px solid var(--drift);
    padding: 0.85rem 1.15rem;
    border-radius: 0 8px 8px 0;
    font-size: 0.89rem;
    line-height: 1.58;
    color: var(--ink-soft);
}
.author-note strong { color: var(--ink); }
.author-sig {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--ink-muted);
    margin-top: 0.35rem;
}

/* KPI Grid */
.kpi-grid-4 {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.9rem;
    margin: 0.65rem 0 1.3rem 0;
}
@media (max-width: 900px) {
    .kpi-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
    .kpi-grid-4 { grid-template-columns: 1fr; }
}
.kpi-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.15rem;
    border-top: 3px solid var(--ink);
}
.kpi-box.drift { border-top-color: var(--drift); }
.kpi-box.preserve { border-top-color: var(--preserve); }
.kpi-box.amber { border-top-color: var(--amber); }
.kpi-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-muted);
    margin-bottom: 0.25rem;
}
.kpi-num {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    line-height: 1.12;
    color: var(--ink);
}
.kpi-num.drift-txt { color: var(--drift); }
.kpi-num.preserve-txt { color: var(--preserve); }
.kpi-sub {
    font-size: 0.77rem;
    color: var(--ink-muted);
    margin-top: 0.28rem;
    line-height: 1.35;
}

/* Concept Editorial Card */
.concept-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}
.concept-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-bottom: 0.35rem;
}
.concept-native {
    font-size: 1.55rem;
    font-weight: 600;
    color: var(--ink);
}
.concept-roman {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.2rem;
    font-style: italic;
    color: var(--ink-soft);
    margin-left: 0.5rem;
}
.tag-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    background: var(--paper);
    color: var(--ink-soft);
}
.anchor-banner {
    background: var(--preserve-soft);
    border: 1px solid var(--preserve-border);
    border-radius: 8px;
    padding: 0.65rem 0.95rem;
    font-size: 0.84rem;
    color: #134E4A;
    margin-top: 0.65rem;
}

/* Hop Strip */
.hop-strip {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.55rem;
    margin: 0.6rem 0 1.25rem 0;
}
@media (max-width: 980px) {
    .hop-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
    .hop-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.hop-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-top: 3px solid var(--drift);
    border-radius: 8px;
    padding: 0.65rem 0.72rem;
}
.hop-card.anchored { border-top-color: var(--preserve); }
.hop-idx {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 600;
    color: var(--ink-muted);
    text-transform: uppercase;
}
.hop-text {
    font-size: 0.80rem;
    line-height: 1.38;
    color: var(--ink);
    margin: 0.32rem 0 0.4rem 0;
    min-height: 2.6rem;
}
.hop-metric {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    color: var(--drift);
}
.hop-metric.anchored { color: var(--preserve); }

/* Grade Cards */
.grade-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 0.6rem;
}
@media (max-width: 720px) {
    .grade-row { grid-template-columns: 1fr; }
}
.grade-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.grade-letter {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1;
}

/* Token Pills */
.token-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.8rem;
}
.token-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.38rem;
    margin-top: 0.55rem;
}
.tok {
    font-family: 'JetBrains Mono', 'Noto Sans Kannada', 'Noto Sans Devanagari',
                 'Noto Sans Tamil', 'Noto Sans Telugu', 'Noto Sans Bengali',
                 'Noto Sans Malayalam', 'Noto Sans Gujarati', 'Noto Sans Gurmukhi', monospace;
    font-size: 0.82rem;
    padding: 0.22rem 0.48rem;
    border-radius: 5px;
    border: 1px solid var(--border-strong);
    background: #F5F5F4;
    color: var(--ink);
}
.tok-en {
    background: var(--preserve-soft);
    border-color: var(--preserve-border);
    color: #115E59;
}
.tok-frag {
    background: var(--drift-soft);
    border-color: var(--drift-border);
    color: #9A3412;
}
.tok-spm {
    background: #EFF6FF;
    border-color: #BFDBFE;
    color: #1E3A8A;
}

/* Literature Cards */
.lit-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.9rem;
    margin-top: 0.65rem;
}
@media (max-width: 780px) {
    .lit-grid { grid-template-columns: 1fr; }
}
.lit-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--ink);
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.15rem;
}
.lit-card.teal { border-left-color: var(--preserve); }
.lit-card.drift { border-left-color: var(--drift); }
.lit-venue {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    color: var(--ink-muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.lit-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--ink);
    margin: 0.22rem 0 0.35rem 0;
}
.lit-body {
    font-size: 0.84rem;
    line-height: 1.5;
    color: var(--ink-soft);
    margin: 0;
}

/* Section Typography */
.sec-h {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.42rem;
    font-weight: 700;
    color: var(--ink);
    margin: 0.7rem 0 0.15rem 0;
    letter-spacing: -0.015em;
}
.sec-sub {
    font-size: 0.87rem;
    color: var(--ink-muted);
    margin-bottom: 0.75rem;
    line-height: 1.5;
}

/* Tabs styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.28rem;
    margin-bottom: 1.15rem;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Inter', sans-serif;
    font-size: 0.83rem;
    font-weight: 600;
    color: var(--ink-soft);
    border-radius: 7px;
    padding: 0.44rem 0.72rem;
}
.stTabs [aria-selected="true"] {
    background: var(--ink) !important;
    color: #FAF9F6 !important;
}
.stTabs [data-baseweb="tab-highlight"] { display: none; }

.paper-note {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--preserve);
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.15rem;
    font-size: 0.87rem;
    line-height: 1.58;
    color: var(--ink-soft);
    margin: 0.5rem 0 1rem 0;
}

/* Cultural Bridges Editorial Cards */
.bridge-lead {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--preserve);
    border-radius: 0 10px 10px 0;
    padding: 0.95rem 1.25rem;
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.04rem;
    line-height: 1.54;
    color: var(--ink-soft);
    margin-bottom: 1rem;
}
.bridge-split {
    display: grid;
    grid-template-columns: 1fr 1.65fr;
    gap: 1rem;
    margin: 0.7rem 0 1rem 0;
}
@media (max-width: 860px) {
    .bridge-split { grid-template-columns: 1fr; }
}
.bridge-loss-card {
    background: var(--drift-soft);
    border: 1px solid var(--drift-border);
    border-top: 4px solid var(--drift);
    border-radius: 10px;
    padding: 1.15rem 1.25rem;
}
.bridge-loss-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #9A3412;
    margin-bottom: 0.45rem;
}
.bridge-gloss {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--drift);
    margin: 0.1rem 0 0.35rem 0;
}
.bridge-siblings-wrap {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
}
@media (max-width: 960px) {
    .bridge-siblings-wrap { grid-template-columns: 1fr; }
}
.bridge-sibling-card {
    background: var(--card);
    border: 1px solid var(--preserve-border);
    border-top: 4px solid var(--preserve);
    border-radius: 10px;
    padding: 0.95rem 1.05rem;
}
.bridge-sib-native {
    font-size: 1.28rem;
    font-weight: 600;
    color: var(--ink);
    margin-top: 0.2rem;
}
.bridge-sib-term {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.05rem;
    font-style: italic;
    color: var(--preserve);
    font-weight: 600;
}
.bridge-res-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    font-weight: 600;
    color: #115E59;
    background: var(--preserve-soft);
    border: 1px solid var(--preserve-border);
    border-radius: 999px;
    padding: 0.12rem 0.48rem;
    margin-top: 0.35rem;
}
.bridge-truth {
    background: var(--preserve-soft);
    border: 1px solid var(--preserve-border);
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.02rem;
    font-style: italic;
    color: #134E4A;
    margin: 0.55rem 0 1.2rem 0;
}
.bridge-compendium-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.5rem 0 1rem 0;
}
@media (max-width: 900px) {
    .bridge-compendium-grid { grid-template-columns: 1fr; }
}
.bridge-mini-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 0.85rem 1rem;
}
.bridge-mini-chain {
    font-size: 0.80rem;
    color: var(--preserve);
    font-weight: 600;
    margin-top: 0.35rem;
    line-height: 1.45;
}

/* High-Stakes Harm Auditor Cards */
.harm-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem;
    margin: 0.7rem 0 1.1rem 0;
}
@media (max-width: 920px) {
    .harm-grid-3 { grid-template-columns: 1fr; }
}
.harm-stage-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-top: 4px solid var(--ink);
    border-radius: 10px;
    padding: 1.05rem 1.18rem;
}
.harm-stage-card.danger {
    background: var(--drift-soft);
    border-color: var(--drift-border);
    border-top-color: var(--drift);
}
.harm-stage-card.safe {
    background: var(--preserve-soft);
    border-color: var(--preserve-border);
    border-top-color: var(--preserve);
}
.harm-stage-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-muted);
    margin-bottom: 0.45rem;
}
.harm-native-quote {
    font-size: 1.08rem;
    font-weight: 600;
    line-height: 1.48;
    color: var(--ink);
    margin: 0.25rem 0 0.35rem 0;
}
.risk-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 700;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    letter-spacing: 0.04em;
    margin-bottom: 0.45rem;
}
.risk-critical {
    background: #FEE2E2;
    color: #991B1B;
    border: 1px solid #FCA5A5;
}
.risk-high {
    background: #FFEDD5;
    color: #9A3412;
    border: 1px solid #FDBA74;
}
.risk-safe {
    background: #CCFBF1;
    color: #115E59;
    border: 1px solid #5EEAD4;
}
.harm-body {
    font-size: 0.84rem;
    line-height: 1.5;
    color: #292524;
    margin: 0.35rem 0 0 0;
}

/* Keepsake Cultural Preservation Card (Community Archive) */
.keepsake-card {
    background: var(--card);
    border: 1px solid var(--border-strong);
    border-top: 5px solid var(--ink);
    border-radius: 12px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 4px 18px rgba(24, 24, 27, 0.05);
    margin-bottom: 0.9rem;
}
.keepsake-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--ink-muted);
    padding-bottom: 0.55rem;
    margin-bottom: 0.7rem;
    border-bottom: 1px solid var(--border);
}
.keepsake-word {
    font-family: 'Newsreader', 'Noto Sans Kannada', 'Noto Sans Devanagari', 'Noto Sans Tamil',
                 'Noto Sans Telugu', 'Noto Sans Bengali', 'Noto Sans Malayalam', 'Noto Sans Gujarati',
                 'Noto Sans Gurmukhi', 'Noto Sans JP', 'Noto Sans KR', 'Noto Sans Arabic', Georgia, serif;
    font-size: 2rem;
    font-weight: 700;
    line-height: 1.15;
    color: var(--ink);
    margin: 0;
}
.keepsake-lang {
    font-size: 0.88rem;
    color: var(--ink-soft);
    margin: 0.2rem 0 0.85rem 0;
}
.keepsake-cols {
    display: grid;
    grid-template-columns: 1fr 1.45fr;
    gap: 0.75rem;
    margin-bottom: 0.75rem;
}
@media (max-width: 720px) {
    .keepsake-cols { grid-template-columns: 1fr; }
}
.keepsake-loss {
    background: var(--drift-soft);
    border: 1px solid var(--drift-border);
    border-radius: 9px;
    padding: 0.85rem 0.95rem;
}
.keepsake-heart {
    background: var(--preserve-soft);
    border: 1px solid var(--preserve-border);
    border-radius: 9px;
    padding: 0.85rem 0.95rem;
}
.keepsake-anchor {
    background: var(--paper);
    border: 1px solid var(--border);
    border-left: 3px solid var(--preserve);
    border-radius: 0 8px 8px 0;
    padding: 0.7rem 0.95rem;
    font-size: 0.82rem;
    line-height: 1.48;
    color: var(--ink-soft);
}
.keepsake-foot {
    display: flex;
    justify-content: space-between;
    font-size: 0.73rem;
    color: var(--ink-muted);
    margin-top: 0.75rem;
    padding-top: 0.55rem;
    border-top: 1px solid var(--border);
}

/* MIT Public Good / Open-Source Guardrail Banner */
.public-good-banner {
    background: linear-gradient(135deg, #F0FDFA 0%, #FFFFFF 65%, #FFF7ED 100%);
    border: 1px solid var(--preserve-border);
    border-left: 4px solid var(--preserve);
    border-radius: 12px;
    padding: 1.15rem 1.35rem;
    margin-bottom: 1.05rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.8rem;
}
.mit-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #115E59;
    background: #CCFBF1;
    border: 1px solid #5EEAD4;
    border-radius: 999px;
    padding: 0.25rem 0.72rem;
    white-space: nowrap;
}

/* Rural Low-Bandwidth Tables & Quiet Note */
.rural-bw-note {
    background: var(--preserve-soft);
    border: 1px solid var(--preserve-border);
    border-left: 3px solid var(--preserve);
    border-radius: 0 8px 8px 0;
    padding: 0.55rem 0.95rem;
    font-size: 0.82rem;
    color: #134E4A;
    margin: 0.2rem 0 0.85rem 0;
}
.lite-wrap {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    overflow-x: auto;
    margin: 0.35rem 0 0.85rem 0;
}
.lite-cap {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-muted);
    margin-bottom: 0.45rem;
}
.lite-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    color: var(--ink);
}
.lite-table th {
    text-align: left;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-muted);
    border-bottom: 1.5px solid var(--border-strong);
    padding: 0.42rem 0.52rem;
}
.lite-table td {
    border-bottom: 1px solid var(--border);
    padding: 0.45rem 0.52rem;
    vertical-align: top;
    line-height: 1.38;
}
.lite-table tr:last-child td { border-bottom: none; }

/* Subtle Editorial 60-Second Guided Tour Banner */
.tour-label {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--ink);
    padding-top: 0.35rem;
    white-space: nowrap;
}
.tour-step-callout {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--preserve);
    border-radius: 0 8px 8px 0;
    padding: 0.55rem 0.95rem;
    font-size: 0.84rem;
    line-height: 1.48;
    color: var(--ink-soft);
    margin: 0.15rem 0 0.75rem 0;
}
.tour-step-callout.drift-step {
    border-left-color: var(--drift);
    background: var(--drift-soft);
}

.footer-editorial {
    text-align: center;
    font-size: 0.78rem;
    color: var(--ink-muted);
    border-top: 1px solid var(--border);
    padding-top: 1.1rem;
    margin-top: 2rem;
    font-family: 'Inter', sans-serif;
}
.footer-editorial a {
    color: var(--drift);
    text-decoration: none;
    font-weight: 500;
}
</style>
""",
    unsafe_allow_html=True,
)


def _render_token_pills(tokens: List[str], css_class_fn) -> str:
    spans = []
    for t in tokens:
        cls = css_class_fn(t)
        spans.append(f'<span class="tok {cls}">{html.escape(t)}</span>')
    return f'<div class="token-wrap">{"".join(spans)}</div>'


def _build_telephone_animator(hops_un: List[dict], hops_an: List[dict], anchored: bool, concept_label: str) -> go.Figure:
    """
    Interactive Plotly 5-Hop "Semantic Telephone" Decay Animator with Play/Pause
    and Hop 0..5 slider. Shows unanchored drift spiraling outward in vermilion
    and (when anchored) snapping back into the deep-teal preservation orbit.
    """
    active_hops = hops_an if anchored else hops_un
    line_color = "#0F766E" if anchored else "#C2410C"
    max_r = 1.25

    fig = go.Figure()

    # Concentric preservation/drift rings
    theta_ring = np.linspace(0, 2 * np.pi, 100)
    for r_val, lbl, col in [
        (0.25, "Preserved Zone", "rgba(15, 118, 110, 0.22)"),
        (0.55, "Moderate Drift", "rgba(180, 83, 9, 0.22)"),
        (0.95, "Semantic Collapse", "rgba(194, 65, 12, 0.25)"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=r_val * np.cos(theta_ring),
                y=r_val * np.sin(theta_ring),
                mode="lines",
                line=dict(color=col, width=1.1, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=0,
            y=r_val + 0.045,
            text=lbl,
            showarrow=False,
            font=dict(size=9.5, family="JetBrains Mono, monospace", color="#78716C"),
        )

    # Trace 3: Faint reference unanchored spiral (always visible when anchored for visual proof!)
    fig.add_trace(
        go.Scatter(
            x=[h["x"] for h in hops_un],
            y=[h["y"] for h in hops_un],
            mode="lines+markers",
            name="Unanchored Baseline Path",
            line=dict(color="rgba(194, 65, 12, 0.35)", width=1.6, dash="dash"),
            marker=dict(size=6, color="rgba(194, 65, 12, 0.42)"),
            text=[f"Unanchored Hop {h['hop']}: {h['text']}<br>Drift: {h['drift']:.3f}" for h in hops_un],
            hovertemplate="%{text}<extra></extra>",
            visible=True if anchored else "legendonly",
        )
    )

    # Trace 4: Animated trajectory path (starts at full path for instant clarity, frames animate 0->5)
    fig.add_trace(
        go.Scatter(
            x=[h["x"] for h in active_hops],
            y=[h["y"] for h in active_hops],
            mode="lines+markers+text",
            name="Anchored Repair Path" if anchored else "Semantic Telephone Decay",
            line=dict(color=line_color, width=3.0),
            marker=dict(size=12, color=line_color, line=dict(width=2, color="#FFFFFF")),
            text=[f"H{h['hop']}" for h in active_hops],
            textposition="top center",
            textfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#18181B"),
            customdata=[[h["direction"], h["text"], h["cosine_retention"], h["drift"], h["semantic_entropy_bits"]] for h in active_hops],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "%{customdata[1]}<br>"
                "Retention: <b>%{customdata[2]:.3f}</b> · Drift: <b>%{customdata[3]:.3f}</b><br>"
                "Entropy: %{customdata[4]:.2f} bits<extra></extra>"
            ),
        )
    )

    # Trace 5: Highlighted active hop marker
    fig.add_trace(
        go.Scatter(
            x=[active_hops[-1]["x"]],
            y=[active_hops[-1]["y"]],
            mode="markers",
            name="Active Hop Cursor",
            marker=dict(size=20, color=line_color, opacity=0.28, line=dict(width=2.5, color=line_color)),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Trace 6: Authentic Cultural Origin (0,0)
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers+text",
            name="Authentic Meaning Origin",
            text=["Origin"],
            textposition="bottom center",
            marker=dict(symbol="star", size=16, color="#0F766E", line=dict(width=1.5, color="#FFFFFF")),
            textfont=dict(size=10.5, family="JetBrains Mono, monospace", color="#0F766E"),
            hovertemplate=f"<b>Authentic Origin</b><br>{html.escape(concept_label)}<extra></extra>",
        )
    )

    # Animation frames for Hops 0..5 (updating traces 4 and 5)
    frames = []
    for k in range(6):
        sub = active_hops[: k + 1]
        frames.append(
            go.Frame(
                name=str(k),
                data=[
                    go.Scatter(
                        x=[h["x"] for h in sub],
                        y=[h["y"] for h in sub],
                        text=[f"H{h['hop']}" for h in sub],
                        customdata=[[h["direction"], h["text"], h["cosine_retention"], h["drift"], h["semantic_entropy_bits"]] for h in sub],
                    ),
                    go.Scatter(
                        x=[sub[-1]["x"]],
                        y=[sub[-1]["y"]],
                    ),
                ],
                traces=[4, 5],
            )
        )
    fig.frames = frames

    fig.update_layout(
        height=440,
        margin=dict(l=20, r=20, t=28, b=62),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family="Inter, sans-serif", color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
        xaxis=dict(range=[-max_r, max_r], showgrid=False, zeroline=True, zerolinecolor="#E7E5E4", title="Semantic Phase X"),
        yaxis=dict(range=[-max_r, max_r], showgrid=False, zeroline=True, zerolinecolor="#E7E5E4", title="Semantic Phase Y", scaleanchor="x", scaleratio=1),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.0,
                y=-0.16,
                showactive=False,
                bgcolor="#FFFFFF",
                bordercolor="#D6D3D1",
                font=dict(family="JetBrains Mono, monospace", size=11, color="#18181B"),
                buttons=[
                    dict(
                        label="▶ Play Hops 0→5",
                        method="animate",
                        args=[None, {"frame": {"duration": 650, "redraw": True}, "fromcurrent": False, "transition": {"duration": 300}}],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=5,
                x=0.29,
                len=0.71,
                y=-0.12,
                pad=dict(t=10, b=0),
                currentvalue=dict(prefix="Hop: ", font=dict(family="JetBrains Mono, monospace", size=11, color="#44403C")),
                font=dict(family="JetBrains Mono, monospace", size=10, color="#78716C"),
                steps=[
                    dict(
                        label=f"H{k}",
                        method="animate",
                        args=[[str(k)], {"frame": {"duration": 300, "redraw": True}, "mode": "immediate", "transition": {"duration": 200}}],
                    )
                    for k in range(6)
                ],
            )
        ],
    )
    return fig


def _build_entropy_decay_figure(hops_un: List[dict], hops_an: List[dict], anchored: bool) -> go.Figure:
    xs = [h["hop"] for h in hops_un]
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=[h["cosine_retention"] for h in hops_un],
            mode="lines+markers",
            name="Unanchored Retention",
            line=dict(color="#C2410C", width=2.6, dash="dash" if anchored else "solid"),
            marker=dict(size=8, color="#C2410C"),
            hovertemplate="Hop %{x} (Unanchored)<br>Cosine Retention: <b>%{y:.3f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=[h["cosine_retention"] for h in hops_an],
            mode="lines+markers",
            name="With Cultural Anchor",
            line=dict(color="#0F766E", width=3.0 if anchored else 1.8),
            marker=dict(size=9 if anchored else 6, color="#0F766E"),
            fill="tonexty" if anchored else None,
            fillcolor="rgba(15, 118, 110, 0.10)" if anchored else None,
            hovertemplate="Hop %{x} (Anchored)<br>Cosine Retention: <b>%{y:.3f}</b><extra></extra>",
        )
    )

    fig.update_layout(
        height=230,
        margin=dict(l=48, r=18, t=28, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family="Inter, sans-serif", color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title="Translation Hop", tickvals=xs, ticktext=[f"H{i}" for i in xs], gridcolor="#E7E5E4"),
        yaxis=dict(title="Retention (cos)", range=[0, 1.08], gridcolor="#E7E5E4"),
    )
    return fig


def _build_triangle_figure(concept: dict, m_data: dict) -> go.Figure:
    """Clean 3-vertex Semantic Similarity Triangle (Original ↔ EN ↔ Back-Translation)."""
    s_oe = float(m_data["sim_orig_en"])
    s_ob = float(m_data["sim_orig_back"])
    s_eb = float(m_data["sim_en_back"])

    verts_x = [0.0, 1.0, 0.5, 0.0]
    verts_y = [0.0, 0.0, 0.86, 0.0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=verts_x,
            y=verts_y,
            mode="lines",
            fill="toself",
            fillcolor="rgba(194, 65, 12, 0.06)",
            line=dict(color="#44403C", width=2),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # Vertex markers
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0, 0.5],
            y=[0.0, 0.0, 0.86],
            mode="markers+text",
            marker=dict(size=14, color=["#0F766E", "#C2410C", "#B45309"], line=dict(width=2, color="#FFFFFF")),
            text=[
                f"Native<br>{concept['romanized']}",
                f"EN Pivot<br>'{concept['english_gloss'][:16]}'",
                "Back-Trans.",
            ],
            textposition=["bottom left", "bottom right", "top center"],
            textfont=dict(size=10.5, family="Inter, sans-serif", color="#18181B"),
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        )
    )
    # Edge similarity annotations
    fig.add_annotation(x=0.5, y=-0.09, text=f"cos(Native ↔ EN) = {s_oe:.3f}", showarrow=False, font=dict(size=10, family="JetBrains Mono, monospace", color="#C2410C"))
    fig.add_annotation(x=0.12, y=0.49, text=f"Orig ↔ Back<br>{s_ob:.3f}", showarrow=False, font=dict(size=9.5, family="JetBrains Mono, monospace", color="#B45309"))
    fig.add_annotation(x=0.88, y=0.49, text=f"EN ↔ Back<br>{s_eb:.3f}", showarrow=False, font=dict(size=9.5, family="JetBrains Mono, monospace", color="#0F766E"))

    fig.update_layout(
        height=205,
        margin=dict(l=30, r=30, t=28, b=26),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(visible=False, range=[-0.28, 1.28]),
        yaxis=dict(visible=False, range=[-0.24, 1.16]),
    )
    return fig


def _build_radar_figure(concept: dict, models_meta: dict) -> go.Figure:
    axes = list(next(iter(concept["models"].values()))["radar"].keys())
    fig = go.Figure()

    for m_key, m_meta in models_meta.items():
        vals = [concept["models"][m_key]["radar"][ax] for ax in axes]
        col = m_meta["color"]
        fig.add_trace(
            go.Scatterpolar(
                r=[*vals, vals[0]],
                theta=[*axes, axes[0]],
                fill="toself",
                name=f"{m_meta['short_label']} ({concept['models'][m_key]['grade']})",
                line=dict(color=col, width=2.2),
                opacity=0.72 if "IndicBERT" in m_key else 0.58,
                hovertemplate=f"<b>{m_meta['short_label']}</b><br>%{{theta}}: <b>%{{r:.1f}}/100</b><extra></extra>",
            )
        )

    fig.update_layout(
        height=390,
        margin=dict(l=65, r=65, t=42, b=36),
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5, font=dict(size=11)),
        polar=dict(
            bgcolor="#FAF9F6",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#E7E5E4", tickfont=dict(size=9.5)),
            angularaxis=dict(gridcolor="#E7E5E4", tickfont=dict(size=11, color="#18181B")),
        ),
    )
    return fig


def _build_atlas_pca_fig(atlas: dict, model_key: str) -> go.Figure:
    df = atlas["df"]
    evr = atlas["evr"]
    fig = go.Figure()

    # Non-anchor cultural & control points
    pts = df[~df["is_anchor"]]
    cat_colors = {
        "Kinship & Honorifics": "#C2410C",
        "Philosophy": "#7C2D12",
        "Ecological & Seasonal Wisdom": "#15803D",
        "Everyday Idioms": "#B45309",
        "Literal Controls": "#0F766E",
    }
    for cat, sub in pts.groupby("category"):
        fig.add_trace(
            go.Scatter(
                x=sub["x"],
                y=sub["y"],
                mode="markers+text",
                name=cat,
                text=sub["language"] if cat == "Literal Controls" else [lbl.split(" (")[0] for lbl in sub["label"]],
                textposition="top center",
                textfont=dict(size=9.2, color="#44403C"),
                marker=dict(size=10.5, color=cat_colors.get(cat, "#44403C"), line=dict(width=1.4, color="#FFFFFF")),
                customdata=sub[["language", "native", "english_gloss", "drift", "angular_deg"]].values,
                hovertemplate=(
                    "<b>%{customdata[1]}</b> (%{customdata[0]})<br>"
                    "Gloss: <i>%{customdata[2]}</i><br>"
                    "Drift: <b>%{customdata[3]:.3f}</b> · θ = %{customdata[4]:.1f}°<extra></extra>"
                ),
            )
        )

    # English category anchors
    anc = df[df["is_anchor"]]
    fig.add_trace(
        go.Scatter(
            x=anc["x"],
            y=anc["y"],
            mode="markers+text",
            name="English Anchors",
            text=[c.replace("EN Anchor · ", "EN: ") for c in anc["label"]],
            textposition="bottom center",
            textfont=dict(size=10, family="JetBrains Mono, monospace", color="#18181B"),
            marker=dict(symbol="diamond", size=14, color="#18181B", line=dict(width=2, color="#FAF9F6")),
            hovertemplate="<b>%{text}</b><extra></extra>",
        )
    )

    fig.update_layout(
        height=470,
        margin=dict(l=55, r=25, t=30, b=52),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family="Inter, sans-serif", color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title=f"PC1 ({evr[0] * 100:.1f}% variance)", gridcolor="#E7E5E4", zerolinecolor="#D6D3D1"),
        yaxis=dict(title=f"PC2 ({evr[1] * 100:.1f}% variance)", gridcolor="#E7E5E4", zerolinecolor="#D6D3D1"),
    )
    return fig


def _build_lang_cat_heatmap(df_mat: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=df_mat.values,
            x=list(df_mat.columns),
            y=list(df_mat.index),
            text=[[f"{v:.2f}" if not np.isnan(v) else "—" for v in row] for row in df_mat.values],
            texttemplate="%{text}",
            textfont=dict(family="JetBrains Mono, monospace", size=12),
            colorscale=[
                [0.0, "#CCFBF1"],
                [0.32, "#FEF3C7"],
                [0.65, "#FDBA74"],
                [1.0, "#C2410C"],
            ],
            zmin=0.05,
            zmax=0.95,
            colorbar=dict(title=dict(text="Mean<br>Drift", font=dict(size=11)), thickness=14),
            hovertemplate="<b>%{y} · %{x}</b><br>Mean Triangle Drift: <b>%{z:.3f}</b><extra></extra>",
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        height=400,
        margin=dict(l=90, r=24, t=20, b=52),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#18181B"),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _build_cultural_bridge_radial_fig(bridges: List[dict], active_bridge: dict, view_mode: str) -> go.Figure:
    """
    Interactive Plotly radial empathy network showing how Indian cultural concepts
    cluster tightly near their global soul-siblings (deep teal) while Western
    flattened English glosses drift far onto the outer rim (vermilion).
    """
    fig = go.Figure()
    theta_ring = np.linspace(0, 2 * np.pi, 120)

    if view_mode == "Focused Radial Empathy Network":
        # Concentric rings separating instinctive empathy zone vs flattened margin
        for r_val, lbl, col in [
            (0.54, "Soul-Sibling Empathy Zone (Resonance ≥ 0.85)", "rgba(15, 118, 110, 0.25)"),
            (1.12, "Flattened English Margin (High Drift)", "rgba(194, 65, 12, 0.28)"),
        ]:
            fig.add_trace(
                go.Scatter(
                    x=r_val * np.cos(theta_ring),
                    y=r_val * np.sin(theta_ring),
                    mode="lines",
                    line=dict(color=col, width=1.2, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_annotation(
                x=0.0,
                y=-r_val - 0.055,
                text=lbl,
                showarrow=False,
                font=dict(size=9.5, family="JetBrains Mono, monospace", color="#78716C"),
            )

        siblings = active_bridge["soul_siblings"]
        # Place soul-siblings evenly on upper/side empathy arc (well away from English vector)
        sib_angles = [math.radians(150), math.radians(90), math.radians(30)]
        for i, sib in enumerate(siblings):
            ang = sib_angles[i % len(sib_angles)]
            dist_r = 0.34 + (1.0 - float(sib["resonance"])) * 1.35
            sx = dist_r * math.cos(ang)
            sy = dist_r * math.sin(ang)

            # Deep teal bridge spoke
            fig.add_trace(
                go.Scatter(
                    x=[0.0, sx],
                    y=[0.0, sy],
                    mode="lines",
                    line=dict(color="#0F766E", width=2.8),
                    hoverinfo="skip",
                    showlegend=(i == 0),
                    name="Sister-Culture Empathy Bridge",
                )
            )
            # Midpoint resonance tag
            fig.add_annotation(
                x=sx * 0.52,
                y=sy * 0.52,
                text=f"{int(round(sib['resonance'] * 100))}%",
                showarrow=False,
                bgcolor="#F0FDFA",
                bordercolor="#99F6E4",
                borderwidth=1,
                font=dict(size=9.5, family="JetBrains Mono, monospace", color="#0F766E"),
            )
            # Sibling node
            fig.add_trace(
                go.Scatter(
                    x=[sx],
                    y=[sy],
                    mode="markers+text",
                    marker=dict(size=20, color="#0F766E", line=dict(width=2.5, color="#FFFFFF")),
                    text=[f"{sib['term']}<br>({sib['native']} · {sib['culture']})"],
                    textposition="top center",
                    textfont=dict(size=11, color="#18181B"),
                    customdata=[[sib["culture"], sib["region"], sib["resonance"], sib["nuance"]]],
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        "Region: %{customdata[1]}<br>"
                        "Shared Resonance: <b>%{customdata[2]:.0%}</b><br>"
                        "%{customdata[3]}<extra></extra>"
                    ),
                    showlegend=(i == 0),
                    name="Global Soul-Sibling",
                )
            )

        # Flattened Western English node pushed outward in vermilion
        en_ang = math.radians(-58)
        en_r = 1.08
        ex = en_r * math.cos(en_ang)
        ey = en_r * math.sin(en_ang)
        fig.add_trace(
            go.Scatter(
                x=[0.0, ex],
                y=[0.0, ey],
                mode="lines",
                line=dict(color="#C2410C", width=2.2, dash="dash"),
                hoverinfo="skip",
                name="English Flattening Drift",
            )
        )
        fig.add_annotation(
            x=ex * 0.55,
            y=ey * 0.55,
            text=f"Drift {active_bridge['english_drift']:.2f}",
            showarrow=False,
            bgcolor="#FFF7ED",
            bordercolor="#FDBA74",
            borderwidth=1,
            font=dict(size=9.5, family="JetBrains Mono, monospace", color="#9A3412"),
        )
        fig.add_trace(
            go.Scatter(
                x=[ex],
                y=[ey],
                mode="markers+text",
                marker=dict(symbol="diamond", size=19, color="#C2410C", line=dict(width=2, color="#FFFFFF")),
                text=[f"English: “{active_bridge['english_flattened_gloss']}”"],
                textposition="bottom center",
                textfont=dict(size=10.5, color="#9A3412"),
                customdata=[[active_bridge["english_drift"], active_bridge["what_english_erases"]]],
                hovertemplate=(
                    "<b>Flattened Western English Gloss</b><br>"
                    "%{text}<br>"
                    "Drift Score: <b>%{customdata[0]:.3f}</b><br>"
                    "%{customdata[1]}<extra></extra>"
                ),
                name="Flattened English Gloss",
            )
        )

        # Center Indian Concept Anchor
        fig.add_trace(
            go.Scatter(
                x=[0.0],
                y=[0.0],
                mode="markers+text",
                marker=dict(size=28, color="#18181B", line=dict(width=3, color="#FAF9F6")),
                text=[f"{active_bridge['romanized']}<br>({active_bridge['native_script']})"],
                textposition="bottom center",
                textfont=dict(size=12, color="#18181B", family="Inter, sans-serif"),
                customdata=[[active_bridge["indian_language"], active_bridge["domain"], active_bridge["indian_essence"]]],
                hovertemplate=(
                    "<b>%{text}</b> · %{customdata[0]}<br>"
                    "Domain: %{customdata[1]}<br>"
                    "%{customdata[2]}<extra></extra>"
                ),
                name="Indian Concept Hub",
            )
        )

        fig.update_layout(
            height=470,
            margin=dict(l=24, r=24, t=36, b=24),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FAF9F6",
            font=dict(family="Inter, sans-serif", color="#18181B"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10.5)),
            xaxis=dict(range=[-1.45, 1.45], visible=False),
            yaxis=dict(range=[-1.35, 1.25], visible=False, scaleanchor="x", scaleratio=1),
        )
        return fig

    # Global Constellation Mode — all 9 Indian hubs + 27 sister-culture nodes + 9 English outer nodes
    for r_val, col in [(0.62, "rgba(24, 24, 27, 0.14)"), (0.98, "rgba(15, 118, 110, 0.22)"), (1.42, "rgba(194, 65, 12, 0.24)")]:
        fig.add_trace(
            go.Scatter(
                x=r_val * np.cos(theta_ring),
                y=r_val * np.sin(theta_ring),
                mode="lines",
                line=dict(color=col, width=1.1, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    n_b = len(bridges)
    for i, b in enumerate(bridges):
        ang = 2 * math.pi * i / n_b + math.pi / 18
        hx, hy = 0.62 * math.cos(ang), 0.62 * math.sin(ang)
        ex, ey = 1.42 * math.cos(ang), 1.42 * math.sin(ang)

        # English outer drift spoke
        fig.add_trace(
            go.Scatter(
                x=[hx, ex], y=[hy, ey], mode="lines",
                line=dict(color="rgba(194, 65, 12, 0.30)", width=1.2, dash="dash"),
                hoverinfo="skip", showlegend=(i == 0), name="English Drift Vector",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[ex], y=[ey], mode="markers+text",
                marker=dict(symbol="diamond", size=9, color="#C2410C"),
                text=[b["english_flattened_gloss"].split(" / ")[0]],
                textposition="top center",
                textfont=dict(size=8.6, color="#9A3412"),
                hovertemplate=f"<b>EN: “{b['english_flattened_gloss']}”</b><br>Flattens {b['romanized']} ({b['indian_language']})<br>Drift: <b>{b['english_drift']:.3f}</b><extra></extra>",
                showlegend=(i == 0), name="Flattened English Gloss",
            )
        )

        # Sister-culture tight empathy cluster around each Indian hub
        for j, sib in enumerate(b["soul_siblings"]):
            s_ang = ang + (j - 1) * 0.19
            sr = 0.98
            sx, sy = sr * math.cos(s_ang), sr * math.sin(s_ang)
            fig.add_trace(
                go.Scatter(
                    x=[hx, sx], y=[hy, sy], mode="lines",
                    line=dict(color="rgba(15, 118, 110, 0.55)", width=1.6),
                    hoverinfo="skip", showlegend=(i == 0 and j == 0), name="Cultural Empathy Bridge",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[sx], y=[sy], mode="markers+text",
                    marker=dict(size=10.5, color="#0F766E", line=dict(width=1.2, color="#FFFFFF")),
                    text=[sib["term"]],
                    textposition="middle center" if False else "top center",
                    textfont=dict(size=8.5, color="#115E59"),
                    hovertemplate=f"<b>{sib['term']} ({sib['native']})</b> · {sib['culture']}<br>Resonance with {b['romanized']}: <b>{sib['resonance']:.0%}</b><br>{sib['nuance']}<extra></extra>",
                    showlegend=(i == 0 and j == 0), name="Global Soul-Sibling",
                )
            )

        # Indian hub node
        fig.add_trace(
            go.Scatter(
                x=[hx], y=[hy], mode="markers+text",
                marker=dict(size=15, color="#18181B", line=dict(width=2, color="#FAF9F6")),
                text=[f"{b['romanized']}"],
                textposition="bottom center",
                textfont=dict(size=9.8, color="#18181B"),
                hovertemplate=f"<b>{b['romanized']} ({b['native_script']})</b> · {b['indian_language']}<br>{b['indian_essence']}<extra></extra>",
                showlegend=(i == 0), name="Indian Concept Hub",
            )
        )

    fig.update_layout(
        height=580,
        margin=dict(l=20, r=20, t=38, b=20),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family="Inter, sans-serif", color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=10.5)),
        xaxis=dict(range=[-1.78, 1.78], visible=False),
        yaxis=dict(range=[-1.75, 1.75], visible=False, scaleanchor="x", scaleratio=1),
    )
    return fig


def _build_harm_reduction_fig(domain_cases: List[dict], domain_name: str) -> go.Figure:
    """Horizontal bar comparison showing Naive AI Drift vs. Culturally-Aware Prompt."""
    labels = [f"{c['language']} · {c['title'].split('(')[0].strip()[:28]}" for c in domain_cases]
    naive_vals = [float(c["naive_drift"]) for c in domain_cases]
    safe_vals = [float(c["safe_drift"]) for c in domain_cases]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=naive_vals,
            orientation="h",
            name="Naive English-Centric AI Drift",
            marker_color="#C2410C",
            text=[f"{v:.2f}" for v in naive_vals],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#9A3412"),
            hovertemplate="<b>%{y}</b><br>Naive Drift: <b>%{x:.3f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=safe_vals,
            orientation="h",
            name="With Safe Context Prompt",
            marker_color="#0F766E",
            text=[f"{v:.2f}" for v in safe_vals],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#115E59"),
            hovertemplate="<b>%{y}</b><br>Safeguarded Drift: <b>%{x:.3f}</b><extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        height=max(250, 78 * len(domain_cases)),
        margin=dict(l=215, r=42, t=34, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family="Inter, sans-serif", color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title=f"Semantic Drift Risk — {domain_name} (1 − cos)", range=[0, 1.08], gridcolor="#E7E5E4"),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _build_proverb_comparison_fig(proverbs: List[dict]) -> go.Figure:
    """Compare Literal AI Metaphor Drift vs. Cultural-Intent Match Drift across 10 proverbs."""
    labels = [f"{p['language']} · {p['theme'][:22]}" for p in proverbs]
    lit_vals = [float(p["literal_drift"]) for p in proverbs]
    int_vals = [float(p["intent_drift"]) for p in proverbs]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=lit_vals,
            orientation="h",
            name="Literal AI Metaphor Drift",
            marker_color="#C2410C",
            text=[f"{v:.2f}" for v in lit_vals],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#9A3412"),
            hovertemplate="<b>%{y}</b><br>Literal AI Drift: <b>%{x:.3f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=int_vals,
            orientation="h",
            name="Cultural-Intent Match Drift",
            marker_color="#0F766E",
            text=[f"{v:.2f}" for v in int_vals],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#115E59"),
            hovertemplate="<b>%{y}</b><br>Intent Match Drift: <b>%{x:.3f}</b><extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        height=max(300, 42 * len(proverbs) + 60),
        margin=dict(l=190, r=42, t=34, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family="Inter, sans-serif", color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title="Metaphor Drift (1 − Cosine Similarity)", range=[0, 1.08], gridcolor="#E7E5E4"),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _build_kinship_drift_fig(items: List[dict], show_anchored: bool) -> go.Figure:
    """Horizontal bar comparison of Western embedding drift vs. Cultural Anchor restoration on kinship terms."""
    labels = [f"{k['term']}  →  “{k['collapsed_english']}”" for k in items]
    west_vals = [float(k["unanchored_drift"]) for k in items]
    anc_vals = [float(k["anchored_drift"]) for k in items]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=west_vals,
            orientation="h",
            name="Western Embedding Drift (Unanchored)",
            marker_color="#C2410C",
            text=[f"{v:.2f}" for v in west_vals],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#9A3412"),
            customdata=[[k["languages"], k["warmth_loss_pct"], k["hierarchy_loss_pct"]] for k in items],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Languages: %{customdata[0]}<br>"
                "Western Drift: <b>%{x:.3f}</b><br>"
                "Warmth Lost: %{customdata[1]}% · Hierarchy Erased: %{customdata[2]}%<extra></extra>"
            ),
        )
    )
    if show_anchored:
        fig.add_trace(
            go.Bar(
                y=labels,
                x=anc_vals,
                orientation="h",
                name="With Cultural Anchor (Restored)",
                marker_color="#0F766E",
                text=[f"{v:.2f}" for v in anc_vals],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=10, color="#115E59"),
                hovertemplate="<b>%{y}</b><br>Anchored Drift: <b>%{x:.3f}</b><extra></extra>",
            )
        )
    fig.update_layout(
        barmode="group",
        height=max(260, 40 * len(items) + 75),
        margin=dict(l=215, r=42, t=34, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family="Inter, sans-serif", color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title="Semantic Drift (1 − Cosine Similarity)", range=[0, 1.08], gridcolor="#E7E5E4"),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def main() -> None:
    try:
        data = load_benchmarks()
    except Exception as exc:
        st.error(f"Could not load benchmark dataset: {exc}")
        st.stop()

    concepts = data["concepts"]
    models_meta = data["models"]
    model_keys = list(models_meta.keys())
    summary = data["summary_metrics"]

    if "ui_lang" not in st.session_state:
        st.session_state["ui_lang"] = "en"
    if "low_bandwidth_mode" not in st.session_state:
        st.session_state["low_bandwidth_mode"] = False
    if "tour_dismissed" not in st.session_state:
        st.session_state["tour_dismissed"] = False
    if "tour_step" not in st.session_state:
        st.session_state["tour_step"] = 0
    if "_tab_idx" not in st.session_state:
        st.session_state["_tab_idx"] = 0
    if "t1_concept_select" not in st.session_state:
        st.session_state["t1_concept_select"] = "kn_abhimana"
    if "t1_cat_filter" not in st.session_state:
        st.session_state["t1_cat_filter"] = "All Categories"
    if "t1_model_select" not in st.session_state:
        st.session_state["t1_model_select"] = "all-MiniLM-L6-v2"
    if "t1_anchor_toggle" not in st.session_state:
        st.session_state["t1_anchor_toggle"] = False
    if "xray_preset_select" not in st.session_state:
        st.session_state["xray_preset_select"] = "kn_abhimana"
    if "bridge_select" not in st.session_state:
        st.session_state["bridge_select"] = "kn_ooru"
    if "bridge_view_radio" not in st.session_state:
        st.session_state["bridge_view_radio"] = "Focused Radial Empathy Network"
    if "kin_anchor_toggle" not in st.session_state:
        st.session_state["kin_anchor_toggle"] = True

    # ── Top Accessibility & Rural Connectivity Bar ───────────────────────────
    ab_left, ab_right = st.columns([2.25, 1.15])
    with ab_left:
        lang = st.radio(
            t("lang_label", st.session_state["ui_lang"]),
            options=list(UI_LANGUAGES.keys()),
            format_func=lambda k: UI_LANGUAGES[k],
            horizontal=True,
            key="ui_lang",
        )
    with ab_right:
        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        low_bw = st.toggle(
            t("low_bw_toggle", lang),
            key="low_bandwidth_mode",
        )

    if low_bw:
        st.markdown(
            f'<div class="rural-bw-note">{t("low_bw_note", lang)}</div>',
            unsafe_allow_html=True,
        )

    # Keep active tab label synchronized cleanly across language switches & tour clicks
    tab_labels = [t(f"tab_{i}", lang) for i in range(1, 9)]
    tabs_sig = inspect.signature(st.tabs).parameters
    supports_tab_key = "key" in tabs_sig and "on_change" in tabs_sig
    if supports_tab_key:
        cur_tab = st.session_state.get("main_tabs")
        if cur_tab in tab_labels:
            st.session_state["_tab_idx"] = tab_labels.index(cur_tab)
        else:
            st.session_state["main_tabs"] = tab_labels[st.session_state["_tab_idx"]]

    # ── Dismissible 60-Second Guided Research Tour Banner ────────────────────
    if not st.session_state["tour_dismissed"]:
        tc_lbl, tc_1, tc_2, tc_3, tc_x = st.columns([1.85, 1.05, 1.05, 1.05, 0.30])
        with tc_lbl:
            st.markdown(f'<div class="tour-label">{t("tour_prompt", lang)}</div>', unsafe_allow_html=True)
        with tc_1:
            if st.button(
                t("tour_btn_1", lang),
                key="tour_step1_btn",
                type="primary" if st.session_state["tour_step"] == 1 else "secondary",
                **_fw(st.button),
            ):
                st.session_state["t1_cat_filter"] = "All Categories"
                st.session_state["t1_concept_select"] = "kn_abhimana"
                st.session_state["t1_model_select"] = "all-MiniLM-L6-v2"
                st.session_state["t1_anchor_toggle"] = False
                st.session_state["_tab_idx"] = 0
                if supports_tab_key:
                    st.session_state["main_tabs"] = tab_labels[0]
                st.session_state["tour_step"] = 1
                st.rerun()
        with tc_2:
            if st.button(
                t("tour_btn_2", lang),
                key="tour_step2_btn",
                type="primary" if st.session_state["tour_step"] == 2 else "secondary",
                **_fw(st.button),
            ):
                st.session_state["xray_preset_select"] = "kn_abhimana"
                st.session_state["_tab_idx"] = 1
                if supports_tab_key:
                    st.session_state["main_tabs"] = tab_labels[1]
                st.session_state["tour_step"] = 2
                st.rerun()
        with tc_3:
            if st.button(
                t("tour_btn_3", lang),
                key="tour_step3_btn",
                type="primary" if st.session_state["tour_step"] == 3 else "secondary",
                **_fw(st.button),
            ):
                st.session_state["bridge_select"] = "kn_ooru"
                st.session_state["bridge_view_radio"] = "Focused Radial Empathy Network"
                st.session_state["t1_cat_filter"] = "All Categories"
                st.session_state["t1_concept_select"] = "kn_abhimana"
                st.session_state["t1_anchor_toggle"] = True
                st.session_state["_tab_idx"] = 2
                if supports_tab_key:
                    st.session_state["main_tabs"] = tab_labels[2]
                st.session_state["tour_step"] = 3
                st.rerun()
        with tc_x:
            if st.button("✕", key="tour_dismiss_btn", help="Dismiss guided tour", **_fw(st.button)):
                st.session_state["tour_dismissed"] = True
                st.session_state["tour_step"] = 0
                st.rerun()

        step_num = st.session_state["tour_step"]
        if step_num in (1, 2, 3):
            step_cls = "drift-step" if step_num in (1, 2) else ""
            if step_num == 3:
                sc_txt, sc_btn = st.columns([3.2, 1.3])
                with sc_txt:
                    st.markdown(f'<div class="tour-step-callout {step_cls}">{t("tour_note_3", lang)}</div>', unsafe_allow_html=True)
                with sc_btn:
                    if st.button(t("tour_view_repaired", lang), key="tour_jump_repaired_btn", **_fw(st.button)):
                        st.session_state["t1_concept_select"] = "kn_abhimana"
                        st.session_state["t1_anchor_toggle"] = True
                        st.session_state["_tab_idx"] = 0
                        if supports_tab_key:
                            st.session_state["main_tabs"] = tab_labels[0]
                        st.rerun()
            else:
                st.markdown(f'<div class="tour-step-callout {step_cls}">{t(f"tour_note_{step_num}", lang)}</div>', unsafe_allow_html=True)

    # ── Editorial Masthead & Author's Note (Immediate Load, No Blank State) ──
    st.markdown(
        f"""
<div class="masthead">
  <div class="meta-ribbon">
    <span>{t("ribbon_title", lang)}</span>
    <span class="status-dot">{t("ribbon_status", lang)}</span>
  </div>
  <h1>{t("hero_title", lang)}</h1>
  <p class="masthead-deck">
    {t("hero_deck", lang)}
  </p>
  <div class="author-note">
    <strong>{t("author_note_label", lang)}</strong> {t("author_note_body", lang, drift=summary['baseline_mean_drift'])}
    <div class="author-sig">{t("author_sig", lang)}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if supports_tab_key:
        tab1, tab2, tab_bridges, tab_harms, tab_preserve, tab_kit, tab3, tab4 = st.tabs(
            tab_labels,
            key="main_tabs",
            on_change="rerun",
        )
    else:
        tab1, tab2, tab_bridges, tab_harms, tab_preserve, tab_kit, tab3, tab4 = st.tabs(tab_labels)

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 1 — MULTI-HOP "SEMANTIC TELEPHONE" SIMULATOR & TRIANGLE LAB
    # ═════════════════════════════════════════════════════════════════════════
    with tab1:
        concept_map: Dict[str, dict] = {c["id"]: c for c in concepts}
        t1_cat_options = ["All Categories", *[cat for cat in data["categories"] if cat != "Literal Controls"]]
        c_col0, c_col1, c_col2, c_col3 = st.columns([1.25, 1.80, 1.35, 1.15])
        with c_col0:
            sel_t1_cat = st.selectbox(
                "Category Filter",
                options=t1_cat_options,
                key="t1_cat_filter",
            )
        t1_filtered_ids = [
            c["id"] for c in concepts
            if sel_t1_cat == "All Categories" or c["category"] == sel_t1_cat
        ]
        if st.session_state.get("t1_concept_select") not in t1_filtered_ids:
            st.session_state["t1_concept_select"] = t1_filtered_ids[0]
        with c_col1:
            sel_concept_id = st.selectbox(
                "Cultural Concept (9 Indian Languages)",
                options=t1_filtered_ids,
                format_func=lambda cid: f"{concept_map[cid]['language']} · {concept_map[cid]['romanized']} ({concept_map[cid]['native']}) — {concept_map[cid]['category']}",
                key="t1_concept_select",
            )
        with c_col2:
            sel_model = st.selectbox(
                "Embedding Encoder Architecture",
                options=model_keys,
                format_func=lambda k: f"{models_meta[k]['short_label']} ({models_meta[k]['family']})",
                key="t1_model_select",
            )
        with c_col3:
            st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
            inject_anchor = st.toggle(
                "Inject Cultural Context Anchor",
                key="t1_anchor_toggle",
                help="Prepends a 1-sentence socio-cultural gloss across all 5 translation hops to snap the drifting vector back toward its authentic meaning.",
            )

        concept = concept_map[sel_concept_id]
        m_data = concept["models"][sel_model]
        hops_un = m_data["hops_unanchored"]
        hops_an = m_data["hops_anchored"]
        active_hops = hops_an if inject_anchor else hops_un

        # Top 4 KPI Cards
        st.markdown(
            f"""
<div class="kpi-grid-4">
  <div class="kpi-box drift">
    <div class="kpi-eyebrow">{t("kpi_baseline", lang)}</div>
    <div class="kpi-num drift-txt">{summary['baseline_mean_drift']:.4f}</div>
    <div class="kpi-sub">Active concept ({html.escape(models_meta[sel_model]['short_label'])}): <b>{m_data['triangle_drift']:.3f}</b></div>
  </div>
  <div class="kpi-box amber">
    <div class="kpi-eyebrow">{t("kpi_angle", lang)}</div>
    <div class="kpi-num">{m_data['angular_shift_deg']:.1f}°</div>
    <div class="kpi-sub">arccos(sim<sub>orig,en</sub>) · 90° = orthogonal</div>
  </div>
  <div class="kpi-box">
    <div class="kpi-eyebrow">{t("kpi_tax", lang)}</div>
    <div class="kpi-num">{summary['mean_tokenization_tax']:.2f}×</div>
    <div class="kpi-sub">Active {html.escape(concept['language'])} ratio: <b>{m_data['fertility_ratio']:.2f}×</b> vs. EN</div>
  </div>
  <div class="kpi-box preserve">
    <div class="kpi-eyebrow">{t("kpi_repair", lang)}</div>
    <div class="kpi-num preserve-txt">+{m_data['anchor_repair_gain_pct']:.1f}%</div>
    <div class="kpi-sub">Drift cut at Hop 5 with 1-sentence gloss</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        # Active Concept Editorial Card
        anchor_html = (
            f'<div class="anchor-banner"><b>✓ Cultural Anchor ACTIVE:</b> {html.escape(concept["anchor"])}</div>'
            if inject_anchor
            else '<div class="kpi-sub" style="margin-top:0.55rem;"><i>Tip: Flip <b>“Inject Cultural Context Anchor”</b> above to watch the decaying 5-hop trajectory snap back toward its true cultural centroid.</i></div>'
        )
        st.markdown(
            f"""
<div class="concept-card">
  <div class="concept-top">
    <div>
      <span class="concept-native">{html.escape(concept['native'])}</span>
      <span class="concept-roman">{html.escape(concept['romanized'])}</span>
    </div>
    <span class="tag-pill">{html.escape(concept['language'])} · {html.escape(concept['category'])} · EN Gloss: “{html.escape(concept['english_gloss'])}”</span>
  </div>
  <p style="font-size:0.91rem;line-height:1.58;color:#44403C;margin:0.2rem 0 0 0;">{html.escape(concept['human_meaning'])}</p>
  {anchor_html}
</div>
""",
            unsafe_allow_html=True,
        )

        # Animator + Decay Curve & 3-Vertex Triangle
        col_anim, col_side = st.columns([1.42, 1.0])
        with col_anim:
            st.markdown(f'<div class="sec-h">{t("t1_anim_h", lang)}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="sec-sub">{t("t1_anim_sub", lang)}</div>',
                unsafe_allow_html=True,
            )
            if low_bw:
                st.markdown(lite_telephone_html(hops_un, hops_an, inject_anchor), unsafe_allow_html=True)
            else:
                tel_fig = _build_telephone_animator(hops_un, hops_an, inject_anchor, f"{concept['romanized']} ({concept['language']})")
                st.plotly_chart(tel_fig, **_fw(st.plotly_chart), config={"displayModeBar": False})

        with col_side:
            st.markdown(f'<div class="sec-h">{t("t1_ent_h", lang)}</div>', unsafe_allow_html=True)
            if low_bw:
                st.markdown(lite_retention_html(hops_un, hops_an), unsafe_allow_html=True)
            else:
                st.plotly_chart(_build_entropy_decay_figure(hops_un, hops_an, inject_anchor), **_fw(st.plotly_chart), config={"displayModeBar": False})
            st.markdown(f'<div class="sec-h" style="margin-top:0.2rem;">{t("t1_tri_h", lang)}</div>', unsafe_allow_html=True)
            if low_bw:
                st.markdown(lite_triangle_svg(concept, m_data), unsafe_allow_html=True)
            else:
                st.plotly_chart(_build_triangle_figure(concept, m_data), **_fw(st.plotly_chart), config={"displayModeBar": False})

        # Hop-by-Hop Live Translated Text Strip
        hop_cards_html = []
        for h in active_hops:
            cls = "anchored" if inject_anchor else ""
            hop_cards_html.append(
                f'<div class="hop-card {cls}">'
                f'<div class="hop-idx">Hop {h["hop"]}</div>'
                f'<div class="hop-text">{html.escape(h["text"])}</div>'
                f'<div class="hop-metric {cls}">Ret: {h["cosine_retention"]:.2f} · H={h["semantic_entropy_bits"]:.2f}b</div>'
                f'</div>'
            )
        st.markdown(f'<div class="hop-strip">{"".join(hop_cards_html)}</div>', unsafe_allow_html=True)

        # 5-Axis Cultural Fidelity Radar & Preservation Grades
        st.markdown(f'<div class="sec-h">{t("t1_radar_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">Side-by-side audit of <b>all-MiniLM-L6-v2</b>, <b>paraphrase-multilingual-MiniLM-L12-v2</b>, '
            'and <b>IndicBERTv2 / LaBSE</b> across five human-centered dimensions.</div>',
            unsafe_allow_html=True,
        )
        if low_bw:
            st.markdown(lite_radar_html(concept, models_meta), unsafe_allow_html=True)
        else:
            st.plotly_chart(_build_radar_figure(concept, models_meta), **_fw(st.plotly_chart), config={"displayModeBar": False})

        grade_cards = []
        for mk, mm in models_meta.items():
            md = concept["models"][mk]
            grade_cards.append(
                f'<div class="grade-card" style="border-left:4px solid {mm["color"]};">'
                f'<div><div style="font-size:0.84rem;font-weight:700;color:#18181B;">{html.escape(mm["short_label"])}</div>'
                f'<div style="font-size:0.75rem;color:#78716C;">{html.escape(mm["params"])}</div>'
                f'<div style="font-size:0.76rem;color:#44403C;margin-top:0.2rem;">Composite Score: <b>{md["radar_mean"]:.1f}/100</b></div></div>'
                f'<div class="grade-letter" style="color:{mm["color"]};">{html.escape(md["grade"])}</div>'
                f'</div>'
            )
        st.markdown(f'<div class="grade-row">{"".join(grade_cards)}</div>', unsafe_allow_html=True)

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 2 — LIVE "TOKENIZATION TAX" X-RAY
    # ═════════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown(f'<div class="sec-h">{t("t2_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">English-centric WordPiece vocabularies assign single whole-word tokens to English, '
            'while shattering Indic <i>aksharas</i> and vowel <i>matras</i> into costly continuation fragments — '
            'raising API compute cost and eroding semantic composition before attention even begins.</div>',
            unsafe_allow_html=True,
        )

        # Quick Concept Picker for Instant Demo
        xray_cid = st.selectbox(
            "Load a Benchmark Concept into X-Ray",
            options=list(concept_map.keys()),
            format_func=lambda cid: f"{concept_map[cid]['language']} · {concept_map[cid]['romanized']} ({concept_map[cid]['native']}) [{concept_map[cid]['category']}]",
            key="xray_preset_select",
        )
        xc = concept_map[xray_cid]
        en_pills = _render_token_pills(xc["tokens_english"], lambda _: "tok-en")
        wp_pills = _render_token_pills(xc["tokens_wordpiece_native"], lambda t: "tok-frag" if t.startswith("##") else "")
        sp_pills = _render_token_pills(xc["tokens_indic_spm"], lambda _: "tok-spm")
        m_base = xc["models"]["all-MiniLM-L6-v2"]

        st.markdown(
            f"""
<div class="token-box">
  <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;">
    <b style="font-size:0.86rem;">English Gloss Tokenization — “{html.escape(xc['english_gloss'])}”</b>
    <span class="tag-pill">{len(xc['tokens_english'])} tokens · {len(xc['english_gloss'].encode('utf-8'))} UTF-8 bytes</span>
  </div>
  {en_pills}
</div>
<div class="token-box">
  <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;">
    <b style="font-size:0.86rem;">Native {html.escape(xc['language'])} · English-Centric WordPiece ({html.escape(xc['native'])})</b>
    <span class="tag-pill" style="color:#9A3412;border-color:#FDBA74;background:#FFF7ED;">{m_base['fertility_ratio']:.2f}× Token Tax · {m_base['byte_inflation']:.2f}× UTF-8 Byte Ratio</span>
  </div>
  {wp_pills}
</div>
<div class="token-box">
  <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;">
    <b style="font-size:0.86rem;">Native {html.escape(xc['language'])} · Indic-Aligned SentencePiece (IndicBERTv2 / LaBSE)</b>
    <span class="tag-pill" style="color:#1E3A8A;border-color:#BFDBFE;background:#EFF6FF;">{xc['models']['IndicBERTv2 / LaBSE']['fertility_ratio']:.2f}× Fertility (Compact)</span>
  </div>
  {sp_pills}
</div>
""",
            unsafe_allow_html=True,
        )

        # Live Custom Sentence Analyzer (Offline, <20ms)
        st.markdown(f'<div class="sec-h" style="margin-top:1.1rem;">{t("t2_live_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">Type <b>any</b> English and Indian-language sentence below (Kannada, Hindi, Tamil, Telugu, '
            'Marathi, Bengali, Malayalam, Gujarati, or Punjabi) for an instant subword fertility and drift-risk diagnostic.</div>',
            unsafe_allow_html=True,
        )

        t_col1, t_col2 = st.columns(2)
        with t_col1:
            custom_en = st.text_input(
                "English Translation / Gloss",
                value="My hometown holds our family memories across generations.",
                key="live_en_input",
            )
        with t_col2:
            custom_in = st.text_input(
                "Native Indian-Language Sentence",
                value="ನಮ್ಮ ಊರು ನಮ್ಮ ಕುಟುಂಬದ ತಲೆಮಾರುಗಳ ನೆನಪುಗಳನ್ನು ಉಳಿಸಿಕೊಂಡಿದೆ.",
                key="live_in_input",
            )

        diag = analyze_custom_tokenization(custom_en, custom_in)
        st.markdown(
            f"""
<div class="kpi-grid-4">
  <div class="kpi-box">
    <div class="kpi-eyebrow">Detected Indic Script</div>
    <div class="kpi-num" style="font-size:1.55rem;">{html.escape(diag['in_script'])}</div>
    <div class="kpi-sub">{diag['in_words']} words · {diag['in_bytes']} UTF-8 bytes</div>
  </div>
  <div class="kpi-box drift">
    <div class="kpi-eyebrow">Token Fertility Tax</div>
    <div class="kpi-num drift-txt">{diag['tax_ratio']:.2f}×</div>
    <div class="kpi-sub">Indic {diag['fertility_in']:.2f} tok/word vs. EN {diag['fertility_en']:.2f}</div>
  </div>
  <div class="kpi-box amber">
    <div class="kpi-eyebrow">UTF-8 Byte Inflation</div>
    <div class="kpi-num">{diag['byte_ratio']:.2f}×</div>
    <div class="kpi-sub">{diag['in_bytes']} bytes vs. {diag['en_bytes']} bytes (EN)</div>
  </div>
  <div class="kpi-box" style="border-top-color:{diag['risk_color']};">
    <div class="kpi-eyebrow">Predicted Drift Risk</div>
    <div class="kpi-num" style="color:{diag['risk_color']};">{diag['drift_risk']:.2f} <span style="font-size:0.95rem;font-family:'JetBrains Mono',monospace;">{diag['risk_label']}</span></div>
    <div class="kpi-sub">Heuristic under English-centric WordPiece</div>
  </div>
</div>
<div class="token-box">
  <b style="font-size:0.84rem;">Custom English WordPiece Preview ({len(diag['en_tokens'])} pills)</b>
  {_render_token_pills(diag['en_tokens'], lambda _: 'tok-en')}
</div>
<div class="token-box">
  <b style="font-size:0.84rem;">Custom {html.escape(diag['in_script'])} Fragmentation Preview ({len(diag['in_tokens'])} pills)</b>
  {_render_token_pills(diag['in_tokens'][:80], lambda t: 'tok-frag' if t.startswith('##') else '')}
</div>
""",
            unsafe_allow_html=True,
        )

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 3 — THE UNIVERSAL CULTURAL BRIDGE (CROSS-CULTURAL EMPATHY MAP)
    # ═════════════════════════════════════════════════════════════════════════
    with tab_bridges:
        try:
            bridges_data = load_cultural_bridges()
            bridges = bridges_data["bridges"]
        except Exception as exc:
            st.error(f"Could not load cultural bridges dataset: {exc}")
            bridges = []

        if bridges:
            bridge_map = {b["id"]: b for b in bridges}
            st.markdown(f'<div class="sec-h">{t("t3_h", lang)}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="bridge-lead">{t("t3_lead", lang)}</div>',
                unsafe_allow_html=True,
            )

            bc1, bc2 = st.columns([1.65, 1.1])
            with bc1:
                sel_bridge_id = st.selectbox(
                    "Select an Untranslatable Indian Concept",
                    options=list(bridge_map.keys()),
                    format_func=lambda bid: (
                        f"{bridge_map[bid]['indian_language']} · {bridge_map[bid]['romanized']} "
                        f"({bridge_map[bid]['native_script']})  ↔  "
                        + " · ".join(s["term"] for s in bridge_map[bid]["soul_siblings"])
                    ),
                    key="bridge_select",
                )
            with bc2:
                bridge_view = st.radio(
                    "Map View",
                    options=["Focused Radial Empathy Network", "Global Constellation (All 9 Bridges)"],
                    horizontal=False,
                    key="bridge_view_radio",
                )

            ab = bridge_map[sel_bridge_id]
            if low_bw:
                st.markdown(lite_bridge_html(bridges, ab, bridge_view), unsafe_allow_html=True)
            else:
                radial_fig = _build_cultural_bridge_radial_fig(bridges, ab, bridge_view)
                st.plotly_chart(radial_fig, **_fw(st.plotly_chart), config={"displayModeBar": False})

            # Side-by-side human contrast: English flattening vs Sister-culture empathy
            sib_cards_html = []
            for sib in ab["soul_siblings"]:
                sib_cards_html.append(
                    f'<div class="bridge-sibling-card">'
                    f'<div class="lit-venue">{html.escape(sib["culture"])} · {html.escape(sib["region"])}</div>'
                    f'<div class="bridge-sib-native">{html.escape(sib["native"])}</div>'
                    f'<div class="bridge-sib-term">{html.escape(sib["term"])}</div>'
                    f'<span class="bridge-res-badge">Resonance: {int(round(sib["resonance"] * 100))}%</span>'
                    f'<p style="font-size:0.81rem;line-height:1.45;color:#44403C;margin:0.5rem 0 0 0;">{html.escape(sib["nuance"])}</p>'
                    f'</div>'
                )

            st.markdown(
                f"""
<div class="bridge-split">
  <div class="bridge-loss-card">
    <div class="bridge-loss-title">What Western English Flattens It Into (High Drift)</div>
    <div class="bridge-gloss">“{html.escape(ab["english_flattened_gloss"])}”</div>
    <span class="tag-pill" style="color:#9A3412;border-color:#FDBA74;background:#FFFFFF;">Drift Score: {ab["english_drift"]:.3f}</span>
    <p style="font-size:0.85rem;line-height:1.52;color:#44403C;margin:0.65rem 0 0.5rem 0;">{html.escape(ab["what_english_erases"])}</p>
    <p style="font-size:0.80rem;line-height:1.45;color:#78716C;margin:0;"><b>{html.escape(ab["indian_language"])} essence ({html.escape(ab["native_script"])}):</b> {html.escape(ab["indian_essence"])}</p>
  </div>
  <div>
    <div class="bridge-loss-title" style="color:#0F766E;">What Sister World Cultures Understand Instinctively</div>
    <div class="bridge-siblings-wrap">{"".join(sib_cards_html)}</div>
  </div>
</div>
<div class="bridge-truth">
  <b>Shared Human Bridge:</b> “{html.escape(ab["shared_human_truth"])}”
</div>
""",
                unsafe_allow_html=True,
            )

            # Scannable compendium of all 9 bridges
            st.markdown('<div class="sec-h">Complete 9-Language Empathy Compendium</div>', unsafe_allow_html=True)
            mini_cards = []
            for b in bridges:
                chain = " ↔ ".join(f"{s['term']}" for s in b["soul_siblings"])
                mini_cards.append(
                    f'<div class="bridge-mini-card">'
                    f'<div class="lit-venue">{html.escape(b["indian_language"])} · {html.escape(b["domain"])}</div>'
                    f'<div style="font-size:1.05rem;font-weight:700;color:#18181B;margin-top:0.2rem;">{html.escape(b["romanized"])} <span style="font-weight:500;color:#78716C;">({html.escape(b["native_script"])})</span></div>'
                    f'<div style="font-size:0.78rem;color:#C2410C;margin-top:0.2rem;">EN flattens → “{html.escape(b["english_flattened_gloss"])}” ({b["english_drift"]:.2f})</div>'
                    f'<div class="bridge-mini-chain">↔ {html.escape(chain)}</div>'
                    f'</div>'
                )
            st.markdown(f'<div class="bridge-compendium-grid">{"".join(mini_cards)}</div>', unsafe_allow_html=True)

            b_csv, b_json, _ = build_bridges_export_payloads()
            bd1, bd2 = st.columns(2)
            with bd1:
                st.download_button(
                    "Export Cultural Bridges (CSV)",
                    data=b_csv,
                    file_name="universal_cultural_bridges.csv",
                    mime="text/csv",
                    **_fw(st.download_button),
                )
            with bd2:
                st.download_button(
                    "Export Cultural Bridges (JSON)",
                    data=b_json,
                    file_name="universal_cultural_bridges.json",
                    mime="application/json",
                    **_fw(st.download_button),
                )

        # ── Proverb-to-Proverb Matcher (10 Indian Proverbs ↔ 4 World Traditions)
        st.markdown("<hr style='border:none;border-top:1px solid #E7E5E4;margin:1.75rem 0 1rem 0;'>", unsafe_allow_html=True)
        try:
            prov_data = load_proverb_bridges()
            all_proverbs = prov_data["proverbs"]
        except Exception as exc:
            st.error(f"Could not load proverb bridges dataset: {exc}")
            all_proverbs = []

        if all_proverbs:
            st.markdown(f'<div class="sec-h">{t("t3_prov_h", lang)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="sec-sub">{t("t3_prov_sub", lang)}</div>', unsafe_allow_html=True)

            pf1, pf2, pf3 = st.columns([0.95, 1.85, 1.05])
            with pf1:
                prov_lang_filter = st.selectbox(
                    "Indian Language",
                    options=["All (10)", "Kannada", "Tamil", "Hindi", "Marathi", "Bengali"],
                    key="prov_lang_filter",
                )
            filtered_proverbs = (
                all_proverbs
                if prov_lang_filter == "All (10)"
                else [p for p in all_proverbs if p["language"] == prov_lang_filter]
            )
            prov_map = {p["id"]: p for p in filtered_proverbs}
            prov_opts = list(prov_map.keys())
            if st.session_state.get("prov_item_select") not in prov_opts:
                st.session_state["prov_item_select"] = prov_opts[0]
            with pf2:
                sel_prov_id = st.selectbox(
                    "Traditional Indian Proverb",
                    options=prov_opts,
                    format_func=lambda pid: f"{prov_map[pid]['language']} · {prov_map[pid]['romanized']} — {prov_map[pid]['theme']}",
                    key="prov_item_select",
                )
            with pf3:
                prov_trad_filter = st.selectbox(
                    "World Tradition",
                    options=["All Traditions", "Japanese", "African", "Latin American", "European"],
                    key="prov_trad_filter",
                )

            ap = prov_map[sel_prov_id]
            matched_eqs = (
                ap["equivalents"]
                if prov_trad_filter == "All Traditions"
                else [e for e in ap["equivalents"] if e["tradition"] == prov_trad_filter]
            )
            if not matched_eqs:
                matched_eqs = ap["equivalents"]
                trad_note = f"<div style='font-size:0.78rem;color:#78716C;margin-bottom:0.4rem;'>Showing all closest matches for <b>{html.escape(ap['romanized'])}</b> ({html.escape(prov_trad_filter)} pair not in this row).</div>"
            else:
                trad_note = ""

            eq_cards_html = []
            for eq in matched_eqs:
                eq_cards_html.append(
                    f'<div class="bridge-sibling-card">'
                    f'<div class="lit-venue">{html.escape(eq["tradition"])} · {html.escape(eq["culture"])}</div>'
                    f'<div class="bridge-sib-native" style="font-size:1.10rem;">{html.escape(eq["native"])}</div>'
                    f'<div class="bridge-sib-term" style="font-size:0.94rem;">“{html.escape(eq["english"])}”</div>'
                    f'<span class="bridge-res-badge">Intent Match: {int(round(eq["match_score"] * 100))}%</span>'
                    f'</div>'
                )

            st.markdown(
                f"""
<div class="bridge-split">
  <div class="bridge-loss-card">
    <div class="bridge-loss-title">Source ({html.escape(ap['language'])}) &amp; Literal AI Mangling</div>
    <div style="font-size:1.26rem;font-weight:600;color:#18181B;line-height:1.4;margin:0.15rem 0;">{html.escape(ap['native'])}</div>
    <div style="font-family:'Newsreader',Georgia,serif;font-style:italic;color:#44403C;font-size:0.94rem;margin-bottom:0.55rem;">{html.escape(ap['romanized'])} · <b>{html.escape(ap['theme'])}</b></div>
    <span class="tag-pill" style="color:#9A3412;border-color:#FDBA74;background:#FFFFFF;">Literal AI Drift: {ap['literal_drift']:.3f}</span>
    <div style="font-family:'Newsreader',Georgia,serif;font-style:italic;font-size:1.08rem;color:#C2410C;margin:0.45rem 0 0.35rem 0;">“{html.escape(ap['literal_ai_mangling'])}”</div>
    <p style="font-size:0.82rem;line-height:1.46;color:#44403C;margin:0;">{html.escape(ap['why_literal_fails'])}</p>
  </div>
  <div>
    <div class="bridge-loss-title" style="color:#0F766E;">Cultural-Intent Wisdom Twins (Intent Drift: {ap['intent_drift']:.3f})</div>
    {trad_note}
    <div class="bridge-siblings-wrap">{"".join(eq_cards_html)}</div>
  </div>
</div>
<div class="bridge-truth">
  <b>Shared Wisdom Across Continents:</b> “{html.escape(ap['shared_wisdom'])}”
</div>
""",
                unsafe_allow_html=True,
            )

            if low_bw:
                st.markdown(lite_proverb_drift_html(filtered_proverbs), unsafe_allow_html=True)
            else:
                st.plotly_chart(
                    _build_proverb_comparison_fig(all_proverbs),
                    **_fw(st.plotly_chart),
                    config={"displayModeBar": False},
                )

            p_csv, p_json = build_proverbs_export_payloads()
            pd1, pd2 = st.columns(2)
            with pd1:
                st.download_button(
                    "Export Proverb Matcher (CSV)",
                    data=p_csv,
                    file_name="proverb_to_proverb_bridges.csv",
                    mime="text/csv",
                    **_fw(st.download_button),
                )
            with pd2:
                st.download_button(
                    "Export Proverb Matcher (JSON)",
                    data=p_json,
                    file_name="proverb_to_proverb_bridges.json",
                    mime="application/json",
                    **_fw(st.download_button),
                )

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 4 — HIGH-STAKES TRANSLATION HARM AUDITOR (SELFLESS PUBLIC UTILITY)
    # ═════════════════════════════════════════════════════════════════════════
    with tab_harms:
        try:
            harms_data = load_high_stakes_harms()
            domains = harms_data["domains"]
            all_cases = harms_data["cases"]
        except Exception as exc:
            st.error(f"Could not load high-stakes harms dataset: {exc}")
            domains, all_cases = [], []

        if domains and all_cases:
            st.markdown(f'<div class="sec-h">{t("t4_h", lang)}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="bridge-lead" style="border-left-color:#C2410C;">{t("t4_lead", lang)}</div>',
                unsafe_allow_html=True,
            )

            domain_names = [d["name"] for d in domains]
            domain_by_name = {d["name"]: d for d in domains}
            selected_domain_name = st.radio(
                "Select Real-World Domain",
                options=domain_names,
                horizontal=True,
                key="harm_domain_radio",
            )
            active_domain = domain_by_name[selected_domain_name]
            domain_cases = [c for c in all_cases if c["domain_id"] == active_domain["id"]]

            st.caption(f"**For {active_domain['audience']}:** {active_domain['lead']}")

            case_map = {c["id"]: c for c in domain_cases}
            case_opts = list(case_map.keys())
            if st.session_state.get("harm_case_select") not in case_opts:
                st.session_state["harm_case_select"] = case_opts[0]
            sel_case_id = st.selectbox(
                "Choose Preloaded Authentic Field Case",
                options=case_opts,
                format_func=lambda cid: f"{case_map[cid]['language']} · {case_map[cid]['title']} [{case_map[cid]['risk_level']}]",
                key="harm_case_select",
            )
            ac = case_map[sel_case_id]
            risk_cls = "risk-critical" if ac["risk_tier"] == "CRITICAL" else "risk-high"
            drift_drop_pct = ((ac["naive_drift"] - ac["safe_drift"]) / max(ac["naive_drift"], 1e-6)) * 100.0

            st.markdown(
                f"""
<div class="harm-grid-3">
  <div class="harm-stage-card">
    <div class="harm-stage-label">1 · Speaker’s Authentic Voice ({html.escape(ac['language'])})</div>
    <span class="tag-pill">{html.escape(ac['speaker_persona'])}</span>
    <div class="harm-native-quote">“{html.escape(ac['native_text'])}”</div>
    <div style="font-size:0.78rem;font-style:italic;color:#78716C;">{html.escape(ac['romanized'])}</div>
    <p class="harm-body"><b>True meaning:</b> {html.escape(ac['actual_meaning'])}</p>
  </div>
  <div class="harm-stage-card danger">
    <div class="harm-stage-label" style="color:#9A3412;">2 · Naive AI Mistranslation</div>
    <span class="risk-badge {risk_cls}">{html.escape(ac['risk_level'])} · DRIFT {ac['naive_drift']:.3f}</span>
    <div class="harm-native-quote" style="color:#9A3412;">“{html.escape(ac['naive_ai_translation'])}”</div>
    <p class="harm-body"><b>Real-world harm:</b> {html.escape(ac['real_world_harm'])}</p>
  </div>
  <div class="harm-stage-card safe">
    <div class="harm-stage-label" style="color:#115E59;">3 · Safe Culturally-Aware Resolution</div>
    <span class="risk-badge risk-safe">DRIFT CUT −{drift_drop_pct:.0f}% → {ac['safe_drift']:.3f}</span>
    <p class="harm-body" style="margin-top:0.2rem;"><b>Safe interpretation:</b> {html.escape(ac['safe_anchored_interpretation'])}</p>
    <p class="harm-body"><b>Recommended action:</b> {html.escape(ac['recommended_action'])}</p>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            # 1-Click Copy Safe Context Prompt Box (native Streamlit copy button!)
            st.markdown('<div class="sec-h">1-Click “Copy Safe Context Prompt” Box</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="sec-sub">Hover the top-right corner of the prompt box below and click the <b>Copy</b> icon '
                'to paste directly into any clinical, legal-aid, or classroom AI assistant.</div>',
                unsafe_allow_html=True,
            )
            prompt_scope = st.radio(
                "Prompt Type",
                options=["Case-Specific Safe Prompt", f"Domain Master System Prompt ({active_domain['name']})"],
                horizontal=True,
                key="harm_prompt_scope",
            )
            prompt_text = (
                ac["copyable_safe_prompt"]
                if prompt_scope == "Case-Specific Safe Prompt"
                else active_domain["master_prompt"]
            )
            st.code(prompt_text, language="markdown")

            # Offline custom field-phrase safeguard generator
            with st.expander("Generate a Safe Context Prompt for Your Own Field Phrase (Offline · Zero API Key)"):
                g1, g2 = st.columns([1.0, 2.2])
                with g1:
                    custom_lang = st.text_input("Source Language", value=ac["language"], key="harm_gen_lang")
                with g2:
                    custom_phrase = st.text_input("Verbatim Phrase (Patient / Farmer / Student)", value=ac["native_text"], key="harm_gen_phrase")
                st.code(build_custom_safe_prompt(selected_domain_name, custom_lang, custom_phrase), language="markdown")

            # Risk Reduction Chart for active domain
            st.markdown(f'<div class="sec-h">Risk Reduction Across {html.escape(active_domain["name"])} Cases</div>', unsafe_allow_html=True)
            if low_bw:
                st.markdown(lite_harm_html(domain_cases, active_domain["name"]), unsafe_allow_html=True)
            else:
                st.plotly_chart(_build_harm_reduction_fig(domain_cases, active_domain["name"]), **_fw(st.plotly_chart), config={"displayModeBar": False})

            # Downloadable Practitioner Safeguard Pack
            h_csv, h_md = build_harms_export_payloads()
            hd1, hd2 = st.columns(2)
            with hd1:
                st.download_button(
                    "Download Safeguard Prompt Pack (Markdown)",
                    data=h_md,
                    file_name="field_safeguard_prompt_pack.md",
                    mime="text/markdown",
                    **_fw(st.download_button),
                )
            with hd2:
                st.download_button(
                    "Download High-Stakes Harm Audit (CSV)",
                    data=h_csv,
                    file_name="high_stakes_translation_harms.csv",
                    mime="text/csv",
                    **_fw(st.download_button),
                )

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 5 — PRESERVE A WORD FROM YOUR CULTURE (OPEN COMMUNITY ARCHIVE)
    # ═════════════════════════════════════════════════════════════════════════
    with tab_preserve:
        st.markdown(f'<div class="sec-h">{t("t5_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="bridge-lead">{t("t5_lead", lang)}</div>',
            unsafe_allow_html=True,
        )

        starters = {
            "Kannada · Mamate (ಮಮತೆ)": (
                "ಮಮತೆ (Mamate)",
                "Kannada · North Karnataka, India",
                "affection / attachment",
                "The quiet, unconditional tenderness of a grandmother who asks whether you have eaten before asking anything else — warmth that expects nothing back.",
                "Community Example",
            ),
            "Korean · Jeong (정)": (
                "정 (Jeong)",
                "Korean · South Korea",
                "affection / fondness",
                "An invisible, enduring bond forged through shared meals, patience, and small silent kindnesses over years — even between people who rarely say 'I love you.'",
                "Community Example",
            ),
            "Spanish · Sobremesa": (
                "Sobremesa",
                "Spanish · Spain & Latin America",
                "after-dinner chat",
                "The unhurried, golden hour after a meal when no one clears the table because everyone is still talking, laughing, and belonging together.",
                "Community Example",
            ),
            "Yiddish · Naches (נחת)": (
                "נחת (Naches)",
                "Yiddish · Ashkenazi Heritage",
                "pride / satisfaction",
                "The overflowing, humble joy in your chest when you watch someone you raised or mentored bloom into their own kind of goodness.",
                "Community Example",
            ),
            "Welsh · Hiraeth": (
                "Hiraeth",
                "Welsh · Cymru (Wales)",
                "homesickness / nostalgia",
                "A deep longing for a home, valley, or season of belonging that lives inside your memory — even if you can never quite return to it as it was.",
                "Community Example",
            ),
        }

        starter_choice = st.selectbox(
            "Load an Inspiration Starter (or overwrite any field with your own family word)",
            options=list(starters.keys()),
            index=0,
            key="preserve_starter_select",
        )
        if st.session_state.get("_last_preserve_starter") != starter_choice:
            sw, sl, swrong, smeaning, scol = starters[starter_choice]
            st.session_state["preserve_word"] = sw
            st.session_state["preserve_lang"] = sl
            st.session_state["preserve_wrong"] = swrong
            st.session_state["preserve_meaning"] = smeaning
            st.session_state["preserve_contrib"] = scol
            st.session_state["_last_preserve_starter"] = starter_choice

        p_left, p_right = st.columns([1.05, 1.28])
        with p_left:
            st.markdown("##### Your Family’s Word")
            v_word = st.text_input(
                "Word or Phrase (Native Script + Transliteration)",
                key="preserve_word",
                placeholder="e.g., ಮಮತೆ (Mamate), 정 (Jeong), Saudade…",
            )
            v_lang = st.text_input(
                "Language & Region / Heritage",
                key="preserve_lang",
                placeholder="e.g., Kannada · Belagavi, India",
            )
            v_wrong = st.text_input(
                "What Literal Translation Gets Wrong",
                key="preserve_wrong",
                placeholder="e.g., affection / attachment",
            )
            v_meaning = st.text_area(
                "What Your Grandmother / Family Actually Means By It",
                height=115,
                key="preserve_meaning",
                placeholder="Describe the lived feeling, memory, or moment this word holds…",
            )
            v_contrib = st.text_input(
                "Optional Attribution (Name, Family, or Hometown)",
                key="preserve_contrib",
                placeholder="Anonymous Cultural Steward",
            )

        bundle = build_community_preservation_bundle(
            word=v_word,
            language_region=v_lang,
            literal_wrong=v_wrong,
            family_meaning=v_meaning,
            contributor=v_contrib,
        )
        diag = bundle["diag"]

        with p_right:
            st.markdown("##### Live Keepsake Preview")
            st.markdown(
                f"""
<div class="keepsake-card">
  <div class="keepsake-meta">
    <span>Open Community Archive · Preservation Card</span>
    <span style="color:#0F766E;font-weight:700;">{html.escape(bundle["specimen_id"])}</span>
  </div>
  <div class="keepsake-word">{html.escape(v_word.strip() or "Mamate (ಮಮತೆ)")}</div>
  <div class="keepsake-lang">{html.escape(v_lang.strip() or "Kannada · Karnataka, India")} &nbsp;·&nbsp; Script: <b>{html.escape(diag["in_script"])}</b></div>
  <div class="keepsake-cols">
    <div class="keepsake-loss">
      <div class="lit-venue" style="color:#9A3412;">What Literal English Misses</div>
      <div style="font-family:'Newsreader',Georgia,serif;font-size:1.18rem;font-style:italic;color:#C2410C;margin-top:0.25rem;">“{html.escape(v_wrong.strip() or "affection / attachment")}”</div>
      <div style="font-family:'JetBrains Mono',monospace;font-size:0.70rem;color:#9A3412;margin-top:0.45rem;">Tax: {diag["tax_ratio"]:.2f}× · Risk: {diag["drift_risk"]:.2f} ({diag["risk_label"]})</div>
    </div>
    <div class="keepsake-heart">
      <div class="lit-venue" style="color:#115E59;">What Our Family Actually Means</div>
      <div style="font-size:0.86rem;line-height:1.5;color:#18181B;margin-top:0.25rem;">{html.escape(v_meaning.strip() or "Warm unconditional care passed down across generations.")}</div>
    </div>
  </div>
  <div class="keepsake-anchor">
    <div class="lit-venue" style="color:#0F766E;margin-bottom:0.2rem;">Auto-Generated Cultural Context Anchor (Est. Drift Cut −{bundle["repair_pct"]:.0f}% → {bundle["safe_drift"]:.2f})</div>
    {html.escape(bundle["anchor_sentence"])}
  </div>
  <div class="keepsake-foot">
    <span>Preserved by: <b>{html.escape(bundle["contributor"])}</b></span>
    <span>cultural-blind-spots · Open Archive</span>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            # Instant Offline Tokenization Tax preview
            pills_html = _render_token_pills(diag["in_tokens"][:48], lambda t: "tok-frag" if t.startswith("##") else "")
            st.markdown(
                f"""
<div class="token-box" style="margin-bottom:0.55rem;">
  <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;">
    <b style="font-size:0.82rem;">Instant Subword Fragmentation Preview ({html.escape(diag['in_script'])})</b>
    <span class="tag-pill" style="color:#9A3412;border-color:#FDBA74;background:#FFF7ED;">{diag['tax_ratio']:.2f}× Token Tax · {diag['byte_ratio']:.2f}× UTF-8 Bytes</span>
  </div>
  {pills_html}
</div>
""",
                unsafe_allow_html=True,
            )

        st.markdown("##### 1-Click Share, Keep & Contribute (100% Free · Zero Backend)")
        st.link_button(
            "Submit to Open Community Dataset (via GitHub) ↗",
            url=bundle["github_issue_url"],
            type="primary",
            **_fw(st.link_button),
        )
        dl_c1, dl_c2, dl_c3 = st.columns(3)
        with dl_c1:
            st.download_button(
                "Download Preservation Card (.svg)",
                data=bundle["svg_bytes"],
                file_name=f"cultural_card_{bundle['slug']}.svg",
                mime="image/svg+xml",
                **_fw(st.download_button),
            )
        with dl_c2:
            st.download_button(
                "Download Printable Card (.html)",
                data=bundle["html_bytes"],
                file_name=f"cultural_card_{bundle['slug']}.html",
                mime="text/html",
                **_fw(st.download_button),
            )
        with dl_c3:
            st.download_button(
                "Download Archival Record (.md)",
                data=bundle["md_bytes"],
                file_name=f"cultural_card_{bundle['slug']}.md",
                mime="text/markdown",
                **_fw(st.download_button),
            )

        with st.expander("Copy Generated Cultural Context Anchor Text"):
            st.code(bundle["anchor_sentence"], language="markdown")

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 6 — FIX YOUR OWN AI (FREE CULTURAL GUARDRAIL KIT FOR AI BUILDERS)
    # ═════════════════════════════════════════════════════════════════════════
    with tab_kit:
        st.markdown(f'<div class="sec-h">{t("t6_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
<div class="public-good-banner">
  <div>
    <div style="font-family:'Newsreader',Georgia,serif;font-size:1.22rem;font-weight:700;color:#18181B;">
      Public-Good Cultural Guardrail Infrastructure
    </div>
    <div style="font-size:0.88rem;color:#44403C;margin-top:0.2rem;">
      {t("t6_mit_sub", lang)}
    </div>
  </div>
  <span class="mit-pill">MIT Open-Source · Public Good · $0 Forever</span>
</div>
""",
            unsafe_allow_html=True,
        )

        all_9_langs = list(data["languages"])
        k_c1, k_c2, k_c3 = st.columns([1.8, 1.35, 0.95])
        with k_c1:
            include_all_langs = st.checkbox("Include all 9 Indian languages", value=False, key="kit_all_langs")
            chosen_langs = st.multiselect(
                "Target Indian Languages",
                options=all_9_langs,
                default=all_9_langs if include_all_langs else ["Kannada", "Hindi", "Tamil", "Marathi", "Telugu"],
                disabled=include_all_langs,
                key="kit_langs_select",
            )
            effective_langs = tuple(all_9_langs) if include_all_langs else tuple(chosen_langs or all_9_langs)
        with k_c2:
            kit_domain = st.radio(
                "Application Domain",
                options=["Healthcare", "Education", "Civic Tech", "Ecology & Climate", "General Chat"],
                horizontal=False,
                key="kit_domain_radio",
            )
        with k_c3:
            kit_threshold = st.slider(
                "Min Drift Threshold",
                min_value=0.30,
                max_value=0.85,
                value=0.50,
                step=0.05,
                help="Include terms whose baseline all-MiniLM-L6-v2 drift meets or exceeds this score.",
                key="kit_drift_slider",
            )

        kit = build_guardrail_kit(effective_langs, kit_domain, float(kit_threshold))

        st.markdown(
            f"""
<div class="kpi-grid-4" style="grid-template-columns:repeat(3,minmax(0,1fr));">
  <div class="kpi-box">
    <div class="kpi-eyebrow">Target Languages Bundled</div>
    <div class="kpi-num">{len(kit['languages'])} / 9</div>
    <div class="kpi-sub">{html.escape(", ".join(kit['languages']))}</div>
  </div>
  <div class="kpi-box drift">
    <div class="kpi-eyebrow">High-Drift Guardrail Terms</div>
    <div class="kpi-num drift-txt">{kit['term_count']}</div>
    <div class="kpi-sub">Domain: <b>{html.escape(kit['domain'])}</b> · Drift ≥ {kit_threshold:.2f}</div>
  </div>
  <div class="kpi-box preserve">
    <div class="kpi-eyebrow">Mean Anchor Repair Gain</div>
    <div class="kpi-num preserve-txt">+{kit['mean_repair_gain_pct']:.1f}%</div>
    <div class="kpi-sub">Expected drift cut across bundled glossary</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.download_button(
            "Download Complete MIT Guardrail Kit (.zip — Prompt + Python + JSON + LICENSE)",
            data=kit["zip_bytes"],
            file_name=f"cultural_guardrail_kit_{kit['domain_slug']}.zip",
            mime="application/zip",
            type="primary",
            **_fw(st.download_button),
        )

        # Artifact 1: System Prompt Guardrail
        st.markdown('<div class="sec-h">1 · System Prompt Guardrail (<code>system_prompt_guardrail.md</code>)</div>', unsafe_allow_html=True)
        st.caption("Hover the top-right corner to copy straight into ChatGPT, Claude, Gemini, or any open-weights LLM system prompt.")
        st.code(kit["system_prompt"], language="markdown")
        st.download_button(
            "Download System Prompt (.md)",
            data=kit["system_prompt"].encode("utf-8"),
            file_name=f"system_prompt_guardrail_{kit['domain_slug']}.md",
            mime="text/markdown",
            **_fw(st.download_button),
        )

        # Artifact 2: Python cultural_anchor() Helper
        st.markdown('<div class="sec-h">2 · Python <code>cultural_anchor()</code> Helper (<code>cultural_guardrail.py</code>)</div>', unsafe_allow_html=True)
        st.caption("Zero external dependencies — wraps our Cultural Anchor Repair logic so any Python app protects nuance before calling an LLM.")
        with st.expander("Preview cultural_anchor() Output Live on a Bundled Term"):
            st.markdown(f"**Sample input:** `{kit['sample_input']}`")
            st.code(kit["sample_output"], language="text")
        st.code(kit["python_helper"], language="python")
        st.download_button(
            "Download Python Helper (cultural_guardrail.py)",
            data=kit["python_helper"].encode("utf-8"),
            file_name="cultural_guardrail.py",
            mime="text/x-python",
            **_fw(st.download_button),
        )

        # Artifact 3: JSON Cultural Glossary for RAG / Eval pipelines
        st.markdown('<div class="sec-h">3 · JSON Cultural Glossary for RAG & Evaluation (<code>cultural_glossary.json</code>)</div>', unsafe_allow_html=True)
        st.caption("Drop directly into vector databases, RAG lookup dictionaries, or automated multilingual evaluation suites.")
        st.code(kit["json_glossary"], language="json")
        st.download_button(
            "Download JSON Cultural Glossary (.json)",
            data=kit["json_glossary"].encode("utf-8"),
            file_name=f"cultural_glossary_{kit['domain_slug']}.json",
            mime="application/json",
            **_fw(st.download_button),
        )

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 7 — KINSHIP INSPECTOR, CROSS-LINGUAL ATLAS & 2025–2026 CONTEXT
    # ═════════════════════════════════════════════════════════════════════════
    with tab3:
        # ── Kinship & Respect Nuance Inspector ───────────────────────────────
        try:
            kin_data = load_kinship_nuances()
            kin_items = kin_data["items"]
        except Exception as exc:
            st.error(f"Could not load kinship nuance dataset: {exc}")
            kin_items = []

        if kin_items:
            st.markdown(f'<div class="sec-h">{t("t7_kin_h", lang)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="sec-sub">{t("t7_kin_sub", lang)}</div>', unsafe_allow_html=True)

            kc1, kc2, kc3 = st.columns([1.15, 1.65, 1.15])
            with kc1:
                kin_bucket = st.selectbox(
                    "Collapsed English Word",
                    options=["All (10)", "brother", "sister", "uncle", "aunt / grandmother"],
                    key="kin_bucket_filter",
                )
            filtered_kin = (
                kin_items
                if kin_bucket == "All (10)"
                else [k for k in kin_items if k["bucket"] == kin_bucket]
            )
            kin_map = {k["id"]: k for k in filtered_kin}
            kin_opts = list(kin_map.keys())
            if st.session_state.get("kin_term_select") not in kin_opts:
                st.session_state["kin_term_select"] = kin_opts[0]
            with kc2:
                sel_kin_id = st.selectbox(
                    "Inspect Kinship Term",
                    options=kin_opts,
                    format_func=lambda kid: f"{kin_map[kid]['term']} ({kin_map[kid]['native_scripts']}) → “{kin_map[kid]['collapsed_english']}”",
                    key="kin_term_select",
                )
            with kc3:
                st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
                kin_anchor_on = st.toggle(
                    "Restore with Cultural Anchor",
                    key="kin_anchor_toggle",
                )

            ak = kin_map[sel_kin_id]
            k_cut = ((ak["unanchored_drift"] - ak["anchored_drift"]) / max(ak["unanchored_drift"], 1e-6)) * 100.0
            st.markdown(
                f"""
<div class="bridge-split">
  <div class="bridge-loss-card">
    <div class="bridge-loss-title">Western Embedding Collapse</div>
    <div style="font-size:1.35rem;font-weight:700;color:#18181B;">{html.escape(ak['term'])} <span style="font-weight:500;color:#78716C;font-size:1.05rem;">({html.escape(ak['native_scripts'])})</span></div>
    <div class="bridge-gloss" style="font-size:1.25rem;">→ “{html.escape(ak['collapsed_english'])}”</div>
    <span class="tag-pill" style="color:#9A3412;border-color:#FDBA74;background:#FFFFFF;">Drift: {ak['unanchored_drift']:.3f} · Warmth Lost: {ak['warmth_loss_pct']}% · Hierarchy Lost: {ak['hierarchy_loss_pct']}%</span>
    <p style="font-size:0.80rem;color:#78716C;margin:0.55rem 0 0 0;"><b>Languages:</b> {html.escape(ak['languages'])}</p>
  </div>
  <div class="harm-stage-card safe">
    <div class="harm-stage-label" style="color:#115E59;">Relational Nuance Restored via Cultural Anchor (−{k_cut:.0f}% → {ak['anchored_drift']:.3f})</div>
    <p class="harm-body"><b>Lineage &amp; Hierarchy:</b> {html.escape(ak['hierarchy_encoded'])}</p>
    <p class="harm-body"><b>Family Warmth:</b> {html.escape(ak['warmth_encoded'])}</p>
    <p class="harm-body"><b>Civic Extension:</b> {html.escape(ak['civic_extension'])}</p>
    <p class="harm-body" style="margin-top:0.5rem;padding-top:0.45rem;border-top:1px solid #99F6E4;font-size:0.80rem;color:#134E4A;"><b>Anchor:</b> {html.escape(ak['cultural_anchor'])}</p>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            if low_bw:
                st.markdown(lite_kinship_drift_html(filtered_kin), unsafe_allow_html=True)
            else:
                st.plotly_chart(
                    _build_kinship_drift_fig(filtered_kin, kin_anchor_on),
                    **_fw(st.plotly_chart),
                    config={"displayModeBar": False},
                )

            kin_df, k_csv, k_json = build_kinship_dataframe_and_exports()
            st.dataframe(
                kin_df[["Kinship Term", "Languages", "English Collapses To", "Western Drift", "Anchored Drift", "Drift Cut (%)", "Warmth Lost (%)", "Hierarchy Lost (%)"]],
                hide_index=True,
                column_config={
                    "Western Drift": st.column_config.ProgressColumn("Western Drift", min_value=0.0, max_value=1.0, format="%.3f"),
                    "Anchored Drift": st.column_config.ProgressColumn("Anchored Drift", min_value=0.0, max_value=1.0, format="%.3f"),
                },
                **_fw(st.dataframe),
            )
            kd1, kd2 = st.columns(2)
            with kd1:
                st.download_button(
                    "Export Kinship Nuance Table (CSV)",
                    data=k_csv,
                    file_name="kinship_respect_nuances.csv",
                    mime="text/csv",
                    **_fw(st.download_button),
                )
            with kd2:
                st.download_button(
                    "Export Kinship Nuance Table (JSON)",
                    data=k_json,
                    file_name="kinship_respect_nuances.json",
                    mime="application/json",
                    **_fw(st.download_button),
                )

        st.markdown("<hr style='border:none;border-top:1px solid #E7E5E4;margin:1.75rem 0 1rem 0;'>", unsafe_allow_html=True)

        atlas_model = st.selectbox(
            "Select Model Embedding Space to Inspect",
            options=model_keys,
            format_func=lambda k: f"{models_meta[k]['short_label']} — {models_meta[k]['family']}",
            index=0,
            key="atlas_model_select",
        )

        st.markdown(f'<div class="sec-h">{t("t7_pca_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sec-sub">Projects all {len(concepts)} cultural concepts, {len(data["controls"])} literal controls, '
            f'and {len(data["categories"])} English category centroids (including <b>Ecological &amp; Seasonal Wisdom</b>) '
            'from 32-D unit space using <code>scikit-learn</code> PCA.</div>',
            unsafe_allow_html=True,
        )
        atlas_cat_sel = st.multiselect(
            "Filter PCA Categories",
            options=list(data["categories"]),
            default=list(data["categories"]),
            key="atlas_cat_filter",
        )
        atlas_pca = compute_atlas_pca(atlas_model)
        if atlas_cat_sel and len(atlas_cat_sel) < len(data["categories"]):
            f_df = atlas_pca["df"][atlas_pca["df"]["category"].isin(atlas_cat_sel)]
            atlas_pca_view = {"df": f_df, "evr": atlas_pca["evr"]}
        else:
            atlas_pca_view = atlas_pca
        if low_bw:
            st.markdown(lite_pca_html(atlas_pca_view), unsafe_allow_html=True)
        else:
            st.plotly_chart(_build_atlas_pca_fig(atlas_pca_view, atlas_model), **_fw(st.plotly_chart), config={"displayModeBar": False})

        st.markdown(f'<div class="sec-h">{t("t7_heat_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">Compare mean Three-Way Triangle Drift across <b>Kinship &amp; Honorifics</b>, '
            '<b>Philosophy</b>, <b>Ecological &amp; Seasonal Wisdom</b>, <b>Everyday Idioms</b>, and <b>Literal Controls</b>.</div>',
            unsafe_allow_html=True,
        )
        heat_df = compute_language_category_heatmap(atlas_model)
        if low_bw:
            st.markdown(lite_heatmap_html(heat_df), unsafe_allow_html=True)
        else:
            st.plotly_chart(_build_lang_cat_heatmap(heat_df), **_fw(st.plotly_chart), config={"displayModeBar": False})
        st.markdown(
            '<div class="paper-note">'
            '<b>Why Ecological Drift Matters:</b> When Western-centric encoders flatten <i>Mungaru</i>, <i>Sawan</i>, '
            '<i>Thinai</i>, <i>Kalboishakhi</i>, or <i>Edavappathi</i> into “rainy season” or “thunderstorm,” AI systems '
            'quietly erase centuries of Traditional Ecological Knowledge (TEK) — sowing cues, wetland rhythms, sacred groves, '
            'and planetary kinship ethics (<i>Vasudhaiva Kutumbakam</i>, <i>Panchamahabhuta</i>).'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown(f'<div class="sec-h">{t("t7_lit_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">Situating this undergraduate audit alongside recent peer-reviewed Indian NLP and '
            'massively multilingual encoder research.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
<div class="lit-grid">
  <div class="lit-card drift">
    <div class="lit-venue">arXiv · 2025 · Tomar et al.</div>
    <div class="lit-title">BharatBBQ: Multilingual Bias Benchmark for Indian Contexts</div>
    <p class="lit-body">Extends Western BBQ across <b>8 languages</b> (English, Hindi, Bengali, Marathi, Tamil, Telugu, Odia, Assamese) and <b>13 Indian social categories</b> (including 3 intersectional groups), showing stereotypes amplify in Indian languages relative to English.</p>
  </div>
  <div class="lit-card drift">
    <div class="lit-venue">AI4Bharat (IIT Madras) · 2025</div>
    <div class="lit-title">Indic-Bias: Fairness Across 85 Indian Identity Groups</div>
    <p class="lit-body">Measures allocative and representational harms across <b>85 Indian identity groups</b> via three structured tasks — <i>plausibility</i>, <i>judgment</i>, and <i>generation</i> — directly complementing our lexical-embedding drift lens.</p>
  </div>
  <div class="lit-card">
    <div class="lit-venue">NAACL 2025 · AI4Bharat & IBM Research</div>
    <div class="lit-title">MILU: Multi-task Indic Language Understanding</div>
    <p class="lit-body">Covers <b>11 languages</b> (10 Indic + English), <b>8 domains</b>, and <b>41–42 subjects</b> drawn from regional Indian exams — revealing persistent gaps in culturally grounded <i>Arts & Humanities</i> and <i>Law</i> relative to STEM.</p>
  </div>
  <div class="lit-card">
    <div class="lit-venue">Findings of NAACL 2025 · IIT Bombay & IBM Research</div>
    <div class="lit-title">Indic-QA Benchmark (Singh et al.)</div>
    <p class="lit-body">Context-grounded extractive and abstractive QA benchmark spanning <b>11 major Indian languages</b>, quantifying performance drops between English translation-test pipelines and native source-language reasoning.</p>
  </div>
</div>
<div class="lit-card teal" style="margin-top:0.9rem;">
  <div class="lit-venue">Johns Hopkins University · Sept 2025 · ModernBERT Architecture</div>
  <div class="lit-title">mmBERT: Annealed Language Learning for Low-Resource Transfer</div>
  <p class="lit-body">Pre-trained on <b>3T+ tokens across 1,800+ languages</b> using phased <i>Annealed Language Learning (ALL)</i> — establishing high-resource representations first before injecting 1,700+ low-resource languages in the final decay phase with inverse temperature sampling, roughly doubling low-resource cross-lingual transfer performance.</p>
</div>
""",
            unsafe_allow_html=True,
        )

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 4 — FORMAL MATH, TRANSPARENCY & 1-CLICK EXPORT
    # ═════════════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown(f'<div class="sec-h">{t("t8_math_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">Every score rendered in this lab follows the exact equations below.</div>',
            unsafe_allow_html=True,
        )

        f1, f2 = st.columns(2)
        with f1:
            st.markdown("**1. Cosine Similarity**")
            st.latex(r"\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2} \in [-1, 1]")
            st.markdown("**2. Three-Way Triangle Drift Score**")
            st.latex(r"D_{\triangle} = 1 - \frac{\cos(\mathbf{v}_{\mathrm{orig}}, \mathbf{v}_{\mathrm{en}}) + \cos(\mathbf{v}_{\mathrm{orig}}, \mathbf{v}_{\mathrm{back}})}{2}")
            st.markdown("**3. Angular Meaning Shift**")
            st.latex(r"\theta = \arccos\!\bigl(\mathrm{clip}(\cos(\mathbf{v}_{\mathrm{orig}}, \mathbf{v}_{\mathrm{en}}), -1, 1)\bigr) \cdot \frac{180^\circ}{\pi}")
        with f2:
            st.markdown("**4. Multi-Hop Semantic Telephone Decay Rate**")
            st.latex(r"\lambda_{\mathrm{hop}} = -\frac{1}{H} \ln\!\left(\frac{\max(R_H, \epsilon)}{R_0}\right), \quad R_h = \cos(\mathbf{v}_0, \mathbf{v}_h)")
            st.markdown("**5. Token Fertility Ratio (Tokenization Tax)**")
            st.latex(r"\tau_{\mathrm{tax}} = \frac{N_{\mathrm{tokens}}(\mathrm{Indic}) / N_{\mathrm{words}}(\mathrm{Indic})}{N_{\mathrm{tokens}}(\mathrm{EN}) / N_{\mathrm{words}}(\mathrm{EN})}")
            st.markdown("**6. Cultural Anchor Repair Gain**")
            st.latex(r"G_{\mathrm{anchor}} = \frac{D_{5,\mathrm{unanchored}} - D_{5,\mathrm{anchored}}}{D_{5,\mathrm{unanchored}}} \times 100\%")

        st.markdown(f'<div class="sec-h" style="margin-top:0.9rem;">{t("t8_meth_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="paper-note">
  <b>Why Precomputed Web Benchmarks?</b> Free-tier Streamlit Community Cloud provides ~1 GB RAM, which cannot safely download
  and execute multiple PyTorch transformer models simultaneously on cold start. To guarantee <b>&lt;2-second boot times, zero crashes,
  zero login walls, and zero API keys required from visitors</b>, this live lab loads precomputed tensors, 5-hop trajectories, and
  subword diagnostics from <code>data/indic_cultural_benchmarks.json</code> (calibrated to preserve Somesh Santosh Hadimani’s
  empirical baseline mean drift of <b>0.8379</b> under <code>all-MiniLM-L6-v2</code>).<br><br>
  <b>Full Local Pipeline Reproduction:</b> Researchers can run the full CLI pipeline locally using <code>python main.py</code>
  (with <code>sentence-transformers</code> installed locally) to compute live 384-D transformer embeddings across any custom corpus
  or HuggingFace model checkpoint. Note that measured cross-lingual drift reflects both semantic compression and WordPiece/BPE
  tokenization asymmetry across Indic scripts.
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown(f'<div class="sec-h">{t("t8_exp_h", lang)}</div>', unsafe_allow_html=True)
        exp_model = st.selectbox(
            "Choose Model Dataset to Export",
            options=model_keys,
            format_func=lambda k: models_meta[k]["short_label"],
            index=0,
            key="export_model_select",
        )
        csv_bytes, json_bytes, exp_df = build_export_payloads(exp_model)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Full Audit Report (CSV)",
                data=csv_bytes,
                file_name=f"cultural_blind_spots_audit_{exp_model.replace('/', '_')}.csv",
                mime="text/csv",
                **_fw(st.download_button),
            )
        with d2:
            st.download_button(
                "Download Full Audit Report (JSON)",
                data=json_bytes,
                file_name=f"cultural_blind_spots_audit_{exp_model.replace('/', '_')}.json",
                mime="application/json",
                **_fw(st.download_button),
            )

        with st.expander(f"Preview Export Table ({len(exp_df)} Curated Cultural Concepts)"):
            exp_cat_opts = ["All Categories", *sorted(exp_df["Category"].unique().tolist())]
            exp_cat = st.selectbox("Filter Preview Category", options=exp_cat_opts, key="export_cat_preview")
            exp_view = exp_df if exp_cat == "All Categories" else exp_df[exp_df["Category"] == exp_cat]
            st.dataframe(
                exp_view[["Language", "Category", "Native Term", "Romanized", "English Gloss", "Triangle Drift (1 - mean)", "Angular Shift (deg)", "Token Fertility (x)", "Preservation Grade"]],
                hide_index=True,
                **_fw(st.dataframe),
            )

        st.markdown('<div class="sec-h">BibTeX Citation</div>', unsafe_allow_html=True)
        st.code(
            """@misc{hadimani2026culturalblindspots,
  title  = {Cultural Blind Spots: Quantifying Cross-Lingual Semantic Drift and Tokenization Bias in Indian Language AI Embeddings},
  author = {Hadimani, Somesh Santosh},
  year   = {2026},
  url    = {https://github.com/hawkinggradia-commits/cultural-blind-spots},
  note   = {Live interactive research lab: https://cultural-blind09-spots.streamlit.app}
}""",
            language="bibtex",
        )

    st.markdown(
        f"""
<div class="footer-editorial">
  {t("footer_text", lang)} ·
  <a href="https://github.com/hawkinggradia-commits/cultural-blind-spots" target="_blank">GitHub Repository</a> ·
  <a href="https://cultural-blind09-spots.streamlit.app" target="_blank">Live App</a>
</div>
""",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
