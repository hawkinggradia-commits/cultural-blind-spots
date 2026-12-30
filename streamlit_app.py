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
    build_dataset_card_markdown,
    build_export_payloads,
    build_guardrail_kit,
    build_harms_export_payloads,
    build_kinship_dataframe_and_exports,
    build_one_page_research_brief,
    build_proverbs_export_payloads,
    compute_atlas_pca,
    compute_category_drift_summary,
    compute_language_category_heatmap,
    compute_statistical_rigor_tables,
    load_benchmarks,
    load_cultural_bridges,
    load_cultural_lens_quiz,
    load_high_stakes_harms,
    load_kinship_nuances,
    load_proverb_bridges,
)
from low_bandwidth_views import (
    lite_bridge_html,
    lite_category_drift_html,
    lite_distribution_stats_html,
    lite_geometry_intuition_svg,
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

# Unified 8-script Indic Unicode font stack for all Plotly charts & canvases
PLOTLY_FONT_STACK = (
    "Inter, Noto Sans Kannada, Noto Sans Devanagari, Noto Sans Tamil, "
    "Noto Sans Telugu, Noto Sans Bengali, Noto Sans Malayalam, "
    "Noto Sans Gujarati, Noto Sans Gurmukhi, sans-serif"
)


def _bar_marker(color: str, shape: str = "") -> dict:
    """Colorblind-safe bar marker combining hue with subtle pattern hatching redundancy."""
    if not shape:
        return dict(color=color)
    return dict(
        color=color,
        pattern=dict(shape=shape, solidity=0.22, fgcolor="rgba(255, 255, 255, 0.58)"),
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
    --ink-muted: #57534E;
    --drift: #C2410C;
    --drift-soft: #FFF7ED;
    --drift-border: #FDBA74;
    --preserve: #0F766E;
    --preserve-soft: #F0FDFA;
    --preserve-border: #99F6E4;
    --amber: #B45309;
    --font-sans: 'Inter', 'Noto Sans Kannada', 'Noto Sans Devanagari', 'Noto Sans Tamil',
                 'Noto Sans Telugu', 'Noto Sans Bengali', 'Noto Sans Malayalam',
                 'Noto Sans Gujarati', 'Noto Sans Gurmukhi', 'Noto Sans JP',
                 'Noto Sans KR', 'Noto Sans Arabic', sans-serif;
    --font-serif: 'Newsreader', 'Noto Sans Kannada', 'Noto Sans Devanagari', 'Noto Sans Tamil',
                  'Noto Sans Telugu', 'Noto Sans Bengali', 'Noto Sans Malayalam',
                  'Noto Sans Gujarati', 'Noto Sans Gurmukhi', Georgia, serif;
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
    overflow-x: hidden;
}

html, body, [class*="css"] {
    font-family: var(--font-sans);
    color: var(--ink);
}

.concept-native, .harm-native-quote, .keepsake-word, .bridge-sib-native, .tok {
    line-height: 1.5;
    font-kerning: normal;
    text-rendering: optimizeLegibility;
    overflow-wrap: anywhere;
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
    font-family: var(--font-serif);
    font-size: 2.55rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.12;
    color: var(--ink);
    margin: 0 0 0.55rem 0;
}
.masthead-deck {
    font-family: var(--font-serif);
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
    font-family: var(--font-serif);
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
    font-family: var(--font-serif);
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
.tek-banner {
    background: #F0F9FF;
    border: 1px solid #BAE6FD;
    border-left: 3px solid #0369A1;
    border-radius: 0 8px 8px 0;
    padding: 0.62rem 0.95rem;
    font-size: 0.83rem;
    line-height: 1.48;
    color: #0C4A6E;
    margin-top: 0.6rem;
}
.kpi-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem;
    margin: 0.65rem 0 1.3rem 0;
}
.kpi-grid-3-compact {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.55rem;
    margin: 0.1rem 0 0.7rem 0;
}
@media (max-width: 720px) {
    .kpi-grid-3 { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
    .kpi-grid-3-compact { grid-template-columns: 1fr; }
    .block-container { padding-left: 0.85rem; padding-right: 0.85rem; padding-top: 1.05rem; }
    .masthead { padding: 1.25rem 1.15rem; }
    .masthead h1 { font-size: 1.82rem; line-height: 1.22; }
    .masthead-deck { font-size: 1.02rem; }
    .keepsake-word { font-size: 1.55rem; }
    .tour-label, .mit-pill { white-space: normal; }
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
    font-family: var(--font-serif);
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
    font-family: var(--font-serif);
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
    font-family: var(--font-serif);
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
    gap: 0.30rem;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.28rem;
    margin-bottom: 1.15rem;
    flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
    font-family: var(--font-sans);
    font-size: 0.80rem;
    font-weight: 600;
    color: var(--ink-soft);
    border-radius: 7px;
    padding: 0.40rem 0.62rem;
}

/* Kinship Collapse Grid & Metric Pills */
.kin-collapse-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.45rem 0 1.05rem 0;
}
@media (max-width: 920px) {
    .kin-collapse-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 540px) {
    .kin-collapse-grid { grid-template-columns: 1fr; }
}
.kin-collapse-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--drift);
    border-radius: 0 9px 9px 0;
    padding: 0.78rem 0.92rem;
}
.kin-collapse-terms {
    font-family: var(--font-serif);
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.3;
}
.kin-collapse-arrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    font-weight: 600;
    color: var(--drift);
    margin: 0.25rem 0 0.28rem 0;
}
.kin-collapse-desc {
    font-size: 0.76rem;
    line-height: 1.42;
    color: var(--ink-muted);
    margin: 0;
}
.kin-meter-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.55rem;
    margin: 0.65rem 0 0.55rem 0;
}
.kin-meter-box {
    background: #FFFFFF;
    border: 1px solid var(--drift-border);
    border-radius: 8px;
    padding: 0.48rem 0.65rem;
}
.kin-meter-box.restored {
    border-color: var(--preserve-border);
    background: #FFFFFF;
}
.kin-example-box {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.62rem 0.78rem;
    margin-top: 0.62rem;
    font-size: 0.81rem;
    line-height: 1.45;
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
    font-family: var(--font-serif);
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
    font-family: var(--font-serif);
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
    font-family: var(--font-serif);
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
    font-family: var(--font-serif);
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
    font-family: var(--font-serif);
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

/* 30-Second "Test Your Cultural Lens" Mini-Challenge */
.quiz-moment-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--ink);
    border-radius: 0 10px 10px 0;
    padding: 0.9rem 1.1rem;
    margin: 0.45rem 0 0.65rem 0;
}
.quiz-ai-flat {
    background: var(--drift-soft);
    border: 1px solid var(--drift-border);
    border-radius: 8px;
    padding: 0.52rem 0.8rem;
    margin-top: 0.55rem;
    font-size: 0.85rem;
    color: #9A3412;
}
.quiz-reveal-box {
    border-radius: 10px;
    padding: 0.88rem 1.05rem;
    margin: 0.55rem 0 0.5rem 0;
    font-size: 0.86rem;
    line-height: 1.5;
}
.quiz-reveal-box.correct {
    background: var(--preserve-soft);
    border: 1px solid var(--preserve-border);
    border-left: 4px solid var(--preserve);
    color: #134E4A;
}
.quiz-reveal-box.learn {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid var(--amber);
    color: #78350F;
}
.quiz-complete-strip {
    background: linear-gradient(135deg, #F0FDFA 0%, #FFFFFF 65%, #FFF7ED 100%);
    border: 1px solid var(--preserve-border);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-top: 0.45rem;
    font-size: 0.86rem;
    color: var(--ink-soft);
}

/* Academic Model & Dataset Card (Datasheets for Datasets) */
.datasheet-meta {
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.7rem 0.95rem;
    font-size: 0.80rem;
    line-height: 1.55;
    color: var(--ink-soft);
    margin-bottom: 0.85rem;
}
.datasheet-sec {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 0.9rem 1.1rem;
    margin-top: 0.75rem;
    font-size: 0.85rem;
    line-height: 1.55;
    color: var(--ink-soft);
}
.datasheet-sec h4 {
    font-family: var(--font-serif);
    font-size: 1.06rem;
    font-weight: 700;
    color: var(--ink);
    margin: 0 0 0.35rem 0;
}
.datasheet-sec ul {
    margin: 0.25rem 0 0 1.15rem;
    padding: 0;
}
.datasheet-sec li {
    margin-bottom: 0.3rem;
}
.brief-ribbon {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--ink);
    border-radius: 0 9px 9px 0;
    padding: 0.55rem 0.9rem;
    font-size: 0.83rem;
    line-height: 1.42;
    color: var(--ink-soft);
}

.why-exists-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--preserve);
    border-radius: 0 10px 10px 0;
    padding: 1.25rem 1.5rem;
    margin: 1.85rem 0 0.6rem 0;
}
.why-exists-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--preserve);
    margin-bottom: 0.22rem;
}
.why-exists-title {
    font-family: var(--font-serif);
    font-size: 1.24rem;
    font-weight: 700;
    color: var(--ink);
    margin: 0 0 0.45rem 0;
}
.why-exists-body {
    font-size: 0.90rem;
    line-height: 1.66;
    color: var(--ink-soft);
    margin: 0;
}

.footer-editorial {
    text-align: center;
    font-size: 0.78rem;
    color: var(--ink-muted);
    border-top: 1px solid var(--border);
    padding-top: 1.1rem;
    margin-top: 1.25rem;
    font-family: var(--font-sans);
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
            font=dict(size=9.5, family="JetBrains Mono, monospace", color="#57534E"),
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
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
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
                font=dict(family="JetBrains Mono, monospace", size=10, color="#57534E"),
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
            marker=dict(size=8, color="#C2410C", symbol="circle"),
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
            marker=dict(size=9 if anchored else 6, color="#0F766E", symbol="diamond"),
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
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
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
            textfont=dict(size=10.5, family=PLOTLY_FONT_STACK, color="#18181B"),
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
    symbols = ["circle", "square", "diamond"]
    dashes = ["solid", "dash", "dot"]

    for idx, (m_key, m_meta) in enumerate(models_meta.items()):
        vals = [concept["models"][m_key]["radar"][ax] for ax in axes]
        col = m_meta["color"]
        fig.add_trace(
            go.Scatterpolar(
                r=[*vals, vals[0]],
                theta=[*axes, axes[0]],
                mode="lines+markers",
                fill="toself",
                name=f"{m_meta['short_label']} ({concept['models'][m_key]['grade']})",
                line=dict(color=col, width=2.2, dash=dashes[idx % len(dashes)]),
                marker=dict(size=6.5, symbol=symbols[idx % len(symbols)], color=col),
                opacity=0.72 if "IndicBERT" in m_key else 0.58,
                hovertemplate=f"<b>{m_meta['short_label']}</b><br>%{{theta}}: <b>%{{r:.1f}}/100</b><extra></extra>",
            )
        )

    fig.update_layout(
        height=390,
        margin=dict(l=65, r=65, t=42, b=36),
        paper_bgcolor="#FFFFFF",
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5, font=dict(size=11)),
        polar=dict(
            bgcolor="#FAF9F6",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#E7E5E4", tickfont=dict(size=9.5)),
            angularaxis=dict(gridcolor="#E7E5E4", tickfont=dict(size=11, color="#18181B")),
        ),
    )
    return fig


def _build_atlas_pca_fig(atlas: dict, model_key: str, category_order: List[str] | None = None) -> go.Figure:
    df = atlas["df"]
    evr = atlas["evr"]
    fig = go.Figure()

    # Colorblind-safe Okabe-Ito/Tol palette + distinct geometric marker symbols per category
    pts = df[~df["is_anchor"]]
    cat_colors = {
        "Kinship & Honorifics": "#C2410C",
        "Philosophy": "#6D28D9",
        "Ecological & Seasonal Wisdom": "#0369A1",
        "Everyday Idioms": "#B45309",
        "Literal Controls": "#0F766E",
    }
    cat_symbols = {
        "Kinship & Honorifics": "circle",
        "Philosophy": "square",
        "Ecological & Seasonal Wisdom": "triangle-up",
        "Everyday Idioms": "pentagon",
        "Literal Controls": "cross",
    }
    fallback_palette = ["#1E3A8A", "#7E22CE", "#0E7490", "#9A3412", "#374151"]
    fallback_symbols = ["circle-open", "square-open", "diamond-open", "triangle-down", "x"]
    present_cats = list(pts["category"].unique())
    ordered_cats = (
        [c for c in category_order if c in present_cats]
        + [c for c in present_cats if c not in category_order]
        if category_order
        else present_cats
    )
    for idx, cat in enumerate(ordered_cats):
        sub = pts[pts["category"] == cat]
        color = cat_colors.get(cat, fallback_palette[idx % len(fallback_palette)])
        sym = cat_symbols.get(cat, fallback_symbols[idx % len(fallback_symbols)])
        fig.add_trace(
            go.Scatter(
                x=sub["x"],
                y=sub["y"],
                mode="markers+text",
                name=cat,
                text=sub["language"] if cat == "Literal Controls" else [lbl.split(" (")[0] for lbl in sub["label"]],
                textposition="top center",
                textfont=dict(size=9.2, color="#44403C"),
                marker=dict(size=10.5, symbol=sym, color=color, line=dict(width=1.4, color="#FFFFFF")),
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
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title=f"PC1 ({evr[0] * 100:.1f}% variance)", gridcolor="#E7E5E4", zerolinecolor="#D6D3D1"),
        yaxis=dict(title=f"PC2 ({evr[1] * 100:.1f}% variance)", gridcolor="#E7E5E4", zerolinecolor="#D6D3D1"),
    )
    return fig


def _build_category_drift_fig(cat_df: pd.DataFrame) -> go.Figure:
    """Grouped horizontal bar chart comparing all benchmark categories across encoders & Cultural Anchoring."""
    labels = [f"{r['Category']} (n={int(r['Count'])})" for _, r in cat_df.iterrows()]
    series = [
        ("all-MiniLM-L6-v2", "all-MiniLM-L6-v2 (English-Centric)", "#C2410C", ""),
        ("Multilingual MiniLM-L12", "Multilingual MiniLM-L12", "#B45309", "/"),
        ("IndicBERTv2 / LaBSE", "IndicBERTv2 / LaBSE", "#1E3A8A", "."),
        ("Anchored Drift (MiniLM-L6)", "With Cultural Anchor (MiniLM-L6 Repaired)", "#0F766E", "\\"),
    ]
    fig = go.Figure()
    for col, legend_name, color, pat in series:
        vals = [float(v) for v in cat_df[col].tolist()]
        fig.add_trace(
            go.Bar(
                y=labels,
                x=vals,
                orientation="h",
                name=legend_name,
                marker=_bar_marker(color, pat),
                text=[f"{v:.2f}" for v in vals],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=9.8, color="#18181B"),
                hovertemplate=f"<b>%{{y}}</b><br>{legend_name}: <b>%{{x:.3f}}</b><extra></extra>",
            )
        )
    fig.add_vline(
        x=0.25,
        line_width=1.2,
        line_dash="dot",
        line_color="#0F766E",
        annotation_text="Preserved Zone (≤ 0.25)",
        annotation_position="bottom right",
        annotation_font=dict(family="JetBrains Mono, monospace", size=9.5, color="#0F766E"),
    )
    fig.update_layout(
        barmode="group",
        height=max(290, 72 * len(cat_df) + 78),
        margin=dict(l=16, r=48, t=40, b=40),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title="Mean Semantic Drift (1 − Cosine Similarity)", range=[0, 1.06], gridcolor="#E7E5E4"),
        yaxis=dict(autorange="reversed", automargin=True),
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
        margin=dict(l=16, r=24, t=20, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
        xaxis=dict(automargin=True),
        yaxis=dict(autorange="reversed", automargin=True),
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
                font=dict(size=9.5, family="JetBrains Mono, monospace", color="#57534E"),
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
                textfont=dict(size=12, color="#18181B", family=PLOTLY_FONT_STACK),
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
            font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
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
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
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
            marker=_bar_marker("#C2410C", ""),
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
            marker=_bar_marker("#0F766E", "\\"),
            text=[f"{v:.2f}" for v in safe_vals],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#115E59"),
            hovertemplate="<b>%{y}</b><br>Safeguarded Drift: <b>%{x:.3f}</b><extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        height=max(250, 78 * len(domain_cases)),
        margin=dict(l=16, r=46, t=34, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title=f"Semantic Drift Risk — {domain_name} (1 − cos)", range=[0, 1.08], gridcolor="#E7E5E4"),
        yaxis=dict(autorange="reversed", automargin=True),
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
            marker=_bar_marker("#C2410C", ""),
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
            marker=_bar_marker("#0F766E", "\\"),
            text=[f"{v:.2f}" for v in int_vals],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#115E59"),
            hovertemplate="<b>%{y}</b><br>Intent Match Drift: <b>%{x:.3f}</b><extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        height=max(300, 42 * len(proverbs) + 60),
        margin=dict(l=16, r=46, t=34, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title="Metaphor Drift (1 − Cosine Similarity)", range=[0, 1.08], gridcolor="#E7E5E4"),
        yaxis=dict(autorange="reversed", automargin=True),
    )
    return fig


def _build_kinship_drift_fig(
    items: List[dict],
    show_anchored: bool,
    western_model: str = "all-MiniLM-L6-v2",
    chart_lens: str = "drift",
) -> go.Figure:
    """
    Interactive Plotly horizontal bar chart comparing Western embedding drift,
    emotional warmth loss, and social hierarchy erasure on Indian kinship terms
    vs. 1-sentence Cultural Anchor restoration.
    """
    labels = [f"{k['term']}  →  “{k['collapsed_english']}”" for k in items]
    fig = go.Figure()

    if chart_lens == "warmth_hierarchy":
        warmth_lost = [int(k["warmth_loss_pct"]) for k in items]
        hier_lost = [int(k["hierarchy_loss_pct"]) for k in items]
        restored_fid = [
            round((int(k.get("anchored_warmth_pct", 93)) + int(k.get("anchored_hierarchy_pct", 95))) / 2.0, 1)
            for k in items
        ]

        fig.add_trace(
            go.Bar(
                y=labels,
                x=warmth_lost,
                orientation="h",
                name="Emotional Warmth Lost by English Collapse (%)",
                marker=_bar_marker("#C2410C", ""),
                text=[f"{v}%" for v in warmth_lost],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=10, color="#9A3412"),
                customdata=[[k["languages"], k["warmth_encoded"]] for k in items],
                hovertemplate=(
                    "<b>%{y}</b> (%{customdata[0]})<br>"
                    "Emotional Warmth Lost: <b>%{x}%</b><br>"
                    "<i>%{customdata[1]}</i><extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Bar(
                y=labels,
                x=hier_lost,
                orientation="h",
                name="Social Hierarchy & Lineage Erased (%)",
                marker=_bar_marker("#B45309", "/"),
                text=[f"{v}%" for v in hier_lost],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=10, color="#78350F"),
                customdata=[[k["languages"], k["hierarchy_encoded"]] for k in items],
                hovertemplate=(
                    "<b>%{y}</b> (%{customdata[0]})<br>"
                    "Social Hierarchy & Lineage Lost: <b>%{x}%</b><br>"
                    "<i>%{customdata[1]}</i><extra></extra>"
                ),
            )
        )
        if show_anchored:
            fig.add_trace(
                go.Bar(
                    y=labels,
                    x=restored_fid,
                    orientation="h",
                    name="Warmth & Hierarchy Restored via Cultural Anchor (%)",
                    marker=_bar_marker("#0F766E", "\\"),
                    text=[f"{v:.0f}%" for v in restored_fid],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono, monospace", size=10, color="#115E59"),
                    customdata=[
                        [k.get("anchored_warmth_pct", 93), k.get("anchored_hierarchy_pct", 95), k["cultural_anchor"]]
                        for k in items
                    ],
                    hovertemplate=(
                        "<b>%{y}</b> · Cultural Anchor Active<br>"
                        "Restored Warmth: <b>%{customdata[0]}%</b> · Restored Hierarchy: <b>%{customdata[1]}%</b><br>"
                        "%{customdata[2]}<extra></extra>"
                    ),
                )
            )

        fig.update_layout(
            barmode="group",
            height=max(290, 48 * len(items) + 80),
            margin=dict(l=16, r=50, t=38, b=38),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FAF9F6",
            font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, font=dict(size=10.5)),
            xaxis=dict(title="Nuance Loss vs. Cultural Anchor Restoration (%)", range=[0, 112], gridcolor="#E7E5E4"),
            yaxis=dict(autorange="reversed", automargin=True),
        )
        return fig

    # Default Lens: Semantic Drift (1 - Cosine Similarity) across Western encoders vs. Cultural Anchor
    mono_vals = [float(k["unanchored_drift"]) for k in items]
    multi_vals = [float(k.get("multilingual_drift", k["unanchored_drift"] * 0.7)) for k in items]
    anc_vals = [float(k["anchored_drift"]) for k in items]

    if western_model in ("all-MiniLM-L6-v2", "both"):
        fig.add_trace(
            go.Bar(
                y=labels,
                x=mono_vals,
                orientation="h",
                name="Western English-Only Drift (all-MiniLM-L6-v2)",
                marker=_bar_marker("#C2410C", ""),
                text=[f"{v:.2f}" for v in mono_vals],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=10, color="#9A3412"),
                customdata=[[k["languages"], k["warmth_loss_pct"], k["hierarchy_loss_pct"], k["native_scripts"]] for k in items],
                hovertemplate=(
                    "<b>%{y}</b> (%{customdata[3]})<br>"
                    "Languages: %{customdata[0]}<br>"
                    "all-MiniLM-L6-v2 Drift: <b>%{x:.3f}</b><br>"
                    "Warmth Lost: <b>%{customdata[1]}%</b> · Hierarchy Erased: <b>%{customdata[2]}%</b><extra></extra>"
                ),
            )
        )
    if western_model in ("paraphrase-multilingual-MiniLM-L12-v2", "both"):
        fig.add_trace(
            go.Bar(
                y=labels,
                x=multi_vals,
                orientation="h",
                name="English-Pivoted Multilingual Drift (MiniLM-L12)",
                marker=_bar_marker("#B45309", "/"),
                text=[f"{v:.2f}" for v in multi_vals],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=10, color="#78350F"),
                customdata=[[k["languages"], k["warmth_loss_pct"], k["hierarchy_loss_pct"]] for k in items],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Languages: %{customdata[0]}<br>"
                    "Multilingual Pivot Drift: <b>%{x:.3f}</b> (still collapses kinship bucket)<br>"
                    "Warmth Lost: %{customdata[1]}% · Hierarchy Erased: %{customdata[2]}%<extra></extra>"
                ),
            )
        )
    if show_anchored:
        base_for_cut = multi_vals if western_model == "paraphrase-multilingual-MiniLM-L12-v2" else mono_vals
        cuts = [((b - a) / max(b, 1e-6)) * 100.0 for b, a in zip(base_for_cut, anc_vals)]
        fig.add_trace(
            go.Bar(
                y=labels,
                x=anc_vals,
                orientation="h",
                name="With Cultural Anchor (Warmth & Hierarchy Restored)",
                marker=_bar_marker("#0F766E", "\\"),
                text=[f"{v:.2f} (−{c:.0f}%)" for v, c in zip(anc_vals, cuts)],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=9.8, color="#115E59"),
                customdata=[
                    [k.get("anchored_warmth_pct", 93), k.get("anchored_hierarchy_pct", 95), k["cultural_anchor"]]
                    for k in items
                ],
                hovertemplate=(
                    "<b>%{y}</b> · Cultural Anchor Restored<br>"
                    "Anchored Drift: <b>%{x:.3f}</b><br>"
                    "Warmth Preserved: <b>%{customdata[0]}%</b> · Hierarchy Preserved: <b>%{customdata[1]}%</b><br>"
                    "%{customdata[2]}<extra></extra>"
                ),
            )
        )

    fig.add_vline(
        x=0.25,
        line_width=1.3,
        line_dash="dot",
        line_color="#0F766E",
        annotation_text="Preserved Zone (≤ 0.25)",
        annotation_position="bottom right",
        annotation_font=dict(family="JetBrains Mono, monospace", size=9.5, color="#0F766E"),
    )

    row_px = 48 if western_model == "both" else 41
    fig.update_layout(
        barmode="group",
        height=max(280, row_px * len(items) + 82),
        margin=dict(l=16, r=68, t=38, b=38),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title="Semantic Drift (1 − Cosine Similarity)", range=[0, 1.12], gridcolor="#E7E5E4"),
        yaxis=dict(autorange="reversed", automargin=True),
    )
    return fig


@st.cache_data(ttl=3600, show_spinner=False)
def _extract_arc_landmarks(_data: dict | None = None) -> List[dict]:
    """Pull real empirical cosine similarities for Indian idioms, controls, and anchored repair."""
    data = _data if _data is not None else load_benchmarks()
    cmap = {c["id"]: c for c in data["concepts"]}
    ctrl_map = {c["id"]: c for c in data["controls"]}
    landmarks: List[dict] = []

    unanchored_ids = [
        ("bn_adda", "Adda"),
        ("ta_paavam", "Paavam"),
        ("ta_thinai", "Thinai"),
        ("kn_mungaru", "Mungaru"),
        ("kn_abhimana", "Abhimana"),
        ("hi_viraha", "Viraha"),
        ("hi_bhaiya", "Bhaiya"),
    ]
    for cid, short_name in unanchored_ids:
        c = cmap.get(cid)
        if not c:
            continue
        m = c["models"]["all-MiniLM-L6-v2"]
        s = max(-1.0, min(1.0, float(m["sim_orig_en"])))
        landmarks.append({
            "label": short_name,
            "full_label": f"{c['romanized']} ({c['language']} · MiniLM-L6)",
            "group": "Unanchored Idiom (all-MiniLM-L6-v2)",
            "gloss": c["english_gloss"],
            "cos": s,
            "theta": round(math.degrees(math.acos(s)), 1),
            "drift": float(m["triangle_drift"]),
            "x": s,
            "y": math.sqrt(max(0.0, 1.0 - s * s)),
            "color": "#C2410C",
        })

    # Multilingual midpoint for Abhimana
    ab = cmap.get("kn_abhimana")
    if ab:
        m_ml = ab["models"]["paraphrase-multilingual-MiniLM-L12-v2"]
        s_ml = max(-1.0, min(1.0, float(m_ml["sim_orig_en"])))
        landmarks.append({
            "label": "Abhimana (L12)",
            "full_label": "Abhimana (Kannada · Multilingual MiniLM-L12)",
            "group": "Multilingual Model (MiniLM-L12)",
            "gloss": ab["english_gloss"],
            "cos": s_ml,
            "theta": round(math.degrees(math.acos(s_ml)), 1),
            "drift": float(m_ml["triangle_drift"]),
            "x": s_ml,
            "y": math.sqrt(max(0.0, 1.0 - s_ml * s_ml)),
            "color": "#B45309",
        })

        # Culturally Anchored Hop-1 retention for Abhimana
        h1 = ab["models"]["all-MiniLM-L6-v2"]["hops_anchored"][1]
        s_an = max(-1.0, min(1.0, float(h1["cosine_retention"])))
        landmarks.append({
            "label": "Abhimana (+Anchor)",
            "full_label": "Abhimana (Kannada · +1-Sentence Cultural Anchor)",
            "group": "Cultural Anchor Repair",
            "gloss": "protective loyal belonging",
            "cos": s_an,
            "theta": round(math.degrees(math.acos(s_an)), 1),
            "drift": float(h1["drift"]),
            "x": s_an,
            "y": math.sqrt(max(0.0, 1.0 - s_an * s_an)),
            "color": "#0F766E",
        })

    # Literal control noun
    kn_ctrl = ctrl_map.get("ctrl_kannada")
    if kn_ctrl:
        mc = kn_ctrl["models"]["all-MiniLM-L6-v2"]
        sc = max(-1.0, min(1.0, float(mc["sim_orig_en"])))
        landmarks.append({
            "label": "Kudiyuva Neeru",
            "full_label": "Kudiyuva Neeru (Kannada Literal Control)",
            "group": "Literal Control",
            "gloss": kn_ctrl["english_gloss"],
            "cos": sc,
            "theta": round(math.degrees(math.acos(sc)), 1),
            "drift": float(mc["triangle_drift"]),
            "x": sc,
            "y": math.sqrt(max(0.0, 1.0 - sc * sc)),
            "color": "#0F766E",
        })

    return landmarks


def _build_geometry_intuition_fig(s_val: float, landmarks: List[dict]) -> go.Figure:
    """Interactive 2D unit-circle Plotly visualizer linking cosine similarity s, angle theta, and D_triangle."""
    s = max(-1.0, min(1.0, float(s_val)))
    theta_rad = math.acos(s)
    theta_deg = math.degrees(theta_rad)
    vx, vy = s, math.sqrt(max(0.0, 1.0 - s * s))
    tb_rad = 0.86 * theta_rad
    bx, by = math.cos(tb_rad), math.sin(tb_rad)

    if s >= 0.70:
        active_col, fill_rgba = "#0F766E", "rgba(15, 118, 110, 0.13)"
    elif s >= 0.35:
        active_col, fill_rgba = "#B45309", "rgba(180, 83, 9, 0.13)"
    elif s >= 0.0:
        active_col, fill_rgba = "#C2410C", "rgba(194, 65, 12, 0.14)"
    else:
        active_col, fill_rgba = "#991B1B", "rgba(153, 27, 27, 0.14)"

    fig = go.Figure()

    # Faint lower unit semicircle for visual balance
    low_t = np.linspace(np.pi, 2 * np.pi, 80)
    fig.add_trace(
        go.Scatter(
            x=np.cos(low_t),
            y=np.sin(low_t),
            mode="lines",
            line=dict(color="rgba(168, 162, 158, 0.35)", width=1.1, dash="dot"),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Color-zoned upper unit semicircle arcs
    zones = [
        (0, 45, "rgba(15, 118, 110, 0.55)", "solid"),
        (45, 70, "rgba(180, 83, 9, 0.55)", "solid"),
        (70, 90, "rgba(194, 65, 12, 0.65)", "solid"),
        (90, 180, "rgba(153, 27, 27, 0.45)", "dash"),
    ]
    for d0, d1, zcol, zdash in zones:
        zt = np.radians(np.linspace(d0, d1, 40))
        fig.add_trace(
            go.Scatter(
                x=np.cos(zt),
                y=np.sin(zt),
                mode="lines",
                line=dict(color=zcol, width=4.0, dash=zdash),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Shaded Three-Way Semantic Distortion Triangle
    fig.add_trace(
        go.Scatter(
            x=[1.0, vx, bx, 1.0],
            y=[0.0, vy, by, 0.0],
            mode="lines",
            fill="toself",
            fillcolor=fill_rgba,
            line=dict(color="rgba(120, 113, 108, 0.55)", width=1.3, dash="dot"),
            name="Three-Way Distortion Triangle",
            hovertemplate="<b>Three-Way Triangle</b><br>Links v_orig, v_en, and v_back on the unit circle.<extra></extra>",
        )
    )

    # Cosine projection lines (dropped perpendicular + x-axis projection segment)
    fig.add_trace(
        go.Scatter(
            x=[vx, vx],
            y=[vy, 0.0],
            mode="lines",
            line=dict(color=active_col, width=1.3, dash="dash"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0, vx],
            y=[0.0, 0.0],
            mode="lines",
            line=dict(color=active_col, width=3.2),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Angle theta arc
    arc_t = np.linspace(0.0, max(theta_rad, 0.02), 45)
    r_arc = 0.27
    fig.add_trace(
        go.Scatter(
            x=r_arc * np.cos(arc_t),
            y=r_arc * np.sin(arc_t),
            mode="lines",
            line=dict(color="#44403C", width=1.8),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    mid_ang = theta_rad / 2.0
    fig.add_annotation(
        x=(r_arc + 0.13) * math.cos(mid_ang),
        y=max(0.07, (r_arc + 0.13) * math.sin(mid_ang)),
        text=f"θ = {theta_deg:.1f}°",
        showarrow=False,
        font=dict(family="JetBrains Mono, monospace", size=10.5, color="#18181B"),
    )

    # Benchmark landmarks on the unit-circle arc
    for grp_name, grp_color in [
        ("Unanchored Idiom (all-MiniLM-L6-v2)", "#C2410C"),
        ("Multilingual Model (MiniLM-L12)", "#B45309"),
        ("Literal Control", "#0F766E"),
        ("Cultural Anchor Repair", "#0F766E"),
    ]:
        sub = [lm for lm in landmarks if lm["group"] == grp_name]
        if not sub:
            continue
        fig.add_trace(
            go.Scatter(
                x=[lm["x"] for lm in sub],
                y=[lm["y"] for lm in sub],
                mode="markers",
                name=grp_name,
                marker=dict(
                    size=10 if grp_name != "Cultural Anchor Repair" else 11.5,
                    symbol="diamond" if grp_name == "Cultural Anchor Repair" else "circle",
                    color=grp_color,
                    line=dict(width=1.4, color="#FFFFFF"),
                ),
                customdata=[[lm["full_label"], lm["gloss"], lm["cos"], lm["theta"], lm["drift"]] for lm in sub],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Gloss: <i>“%{customdata[1]}”</i><br>"
                    "cos = <b>%{customdata[2]:+.3f}</b> · θ = <b>%{customdata[3]:.1f}°</b><br>"
                    "Triangle Drift: <b>%{customdata[4]:.3f}</b><extra></extra>"
                ),
            )
        )

    # Highlight ring on nearest landmark
    if landmarks:
        nearest = min(landmarks, key=lambda lm: abs(lm["cos"] - s))
        fig.add_trace(
            go.Scatter(
                x=[nearest["x"]],
                y=[nearest["y"]],
                mode="markers",
                marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(width=2.0, color=nearest["color"])),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Unit vectors: v_orig, v_back, v_en
    fig.add_trace(
        go.Scatter(
            x=[0.0, bx],
            y=[0.0, by],
            mode="lines+markers",
            name="v_back (Back-Translation)",
            line=dict(color="#57534E", width=1.8, dash="dash"),
            marker=dict(size=[4, 8], color="#57534E"),
            hovertemplate=f"<b>v_back</b><br>cos(v_orig, v_back) = <b>{bx:+.3f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 0.0],
            mode="lines+markers+text",
            name="v_orig (Native Origin)",
            line=dict(color="#0F766E", width=3.2),
            marker=dict(size=[5, 11], color="#0F766E", line=dict(width=1.6, color="#FFFFFF")),
            text=["", "v_orig (1, 0)"],
            textposition="bottom right",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#0F766E"),
            hovertemplate="<b>v_orig</b> = (1.00, 0.00)<br>Authentic native meaning<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0, vx],
            y=[0.0, vy],
            mode="lines+markers+text",
            name="v_en (English Pivot)",
            line=dict(color=active_col, width=3.6),
            marker=dict(size=[5, 13], color=active_col, line=dict(width=2, color="#FFFFFF")),
            text=["", f"v_en<br>s={s:+.2f}"],
            textposition="top center" if vy >= 0.15 else "top left",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color=active_col),
            hovertemplate=f"<b>v_en</b> = ({vx:+.3f}, {vy:.3f})<br>Angle θ = <b>{theta_deg:.1f}°</b><extra></extra>",
        )
    )

    # Non-overlapping arc cluster callouts
    fig.add_annotation(
        x=0.14, y=1.13, text="Unanchored Idioms<br>(78°–86°)", showarrow=False,
        font=dict(size=9.5, family="JetBrains Mono, monospace", color="#9A3412"),
    )
    fig.add_annotation(
        x=0.98, y=0.82, text="Literal Control (~41°)<br>+ Anchor (~33°)", showarrow=False,
        font=dict(size=9.5, family="JetBrains Mono, monospace", color="#0F766E"),
    )
    fig.add_annotation(
        x=-0.78, y=0.92, text="Polarity Inversion<br>(θ > 90°, s < 0)", showarrow=False,
        font=dict(size=9.5, family="JetBrains Mono, monospace", color="#991B1B"),
    )

    fig.update_layout(
        height=395,
        margin=dict(l=22, r=22, t=42, b=24),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=9.6)),
        xaxis=dict(range=[-1.35, 1.38], zeroline=True, zerolinecolor="#D6D3D1", gridcolor="#E7E5E4", title="cos θ  (s)"),
        yaxis=dict(range=[-0.38, 1.28], zeroline=True, zerolinecolor="#D6D3D1", gridcolor="#E7E5E4", scaleanchor="x", scaleratio=1, title="sin θ"),
    )
    return fig


def _build_drift_distribution_fig(
    records: List[dict],
    view_axis: str,
    plot_style: str,
    langs_order: List[str],
    models_meta: dict,
) -> go.Figure:
    """
    Statistical Box-and-Whisker / Violin distribution visualizer comparing drift
    across all 9 languages × 3 models (or 3 models + Cultural Anchor Repair),
    revealing median, IQR, mean ± SD, and worst-case cultural outliers.
    """
    fig = go.Figure()
    fill_alpha = {
        "#C2410C": "rgba(194, 65, 12, 0.24)",
        "#B45309": "rgba(180, 83, 9, 0.24)",
        "#1E3A8A": "rgba(30, 58, 138, 0.22)",
        "#0F766E": "rgba(15, 118, 110, 0.24)",
    }

    if view_axis == "9_langs_x_3_models":
        model_order = list(models_meta.keys())
        m_symbols = ["circle", "square", "diamond", "triangle-up"]
        for m_idx, mk in enumerate(model_order):
            mm = models_meta[mk]
            col = mm["color"]
            m_sym = m_symbols[m_idx % len(m_symbols)]
            sub = [r for r in records if r["model_key"] == mk]
            if not sub:
                continue
            xs = [r["language"] for r in sub]
            ys = [r["drift"] for r in sub]
            cds = [[r["romanized"], r["native"], r["category"], r["english_gloss"], r["repair_gain_pct"]] for r in sub]
            ht = (
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                f"{mm['short_label']} · %{{x}}<br>"
                "Category: %{customdata[2]}<br>"
                "Gloss: <i>“%{customdata[3]}”</i><br>"
                "Drift: <b>%{y:.4f}</b> · Anchor Cut: −%{customdata[4]:.1f}%<extra></extra>"
            )
            if plot_style == "violin":
                fig.add_trace(
                    go.Violin(
                        x=xs,
                        y=ys,
                        name=mm["short_label"],
                        line_color=col,
                        fillcolor=fill_alpha.get(col, "rgba(68,64,60,0.2)"),
                        opacity=0.86,
                        box_visible=True,
                        meanline_visible=True,
                        points="all",
                        pointpos=0,
                        jitter=0.18,
                        spanmode="hard",
                        marker=dict(size=4.8, opacity=0.72, symbol=m_sym),
                        customdata=cds,
                        hovertemplate=ht,
                    )
                )
            else:
                fig.add_trace(
                    go.Box(
                        x=xs,
                        y=ys,
                        name=mm["short_label"],
                        marker_color=col,
                        fillcolor=fill_alpha.get(col, "rgba(68,64,60,0.2)"),
                        boxmean="sd",
                        boxpoints="all",
                        jitter=0.25,
                        pointpos=0,
                        marker=dict(size=5.0, opacity=0.75, symbol=m_sym),
                        customdata=cds,
                        hovertemplate=ht,
                    )
                )

        # Callout for worst-case cultural outlier in baseline model
        base_recs = [r for r in records if r["model_key"] == "all-MiniLM-L6-v2"]
        if base_recs:
            worst = max(base_recs, key=lambda r: r["drift"])
            fig.add_annotation(
                x=worst["language"],
                y=worst["drift"],
                text=f"Worst Outlier: {worst['romanized']} ({worst['drift']:.3f})",
                showarrow=True,
                arrowhead=2,
                ax=28,
                ay=-28,
                bgcolor="#FFF7ED",
                bordercolor="#FDBA74",
                borderwidth=1,
                font=dict(family="JetBrains Mono, monospace", size=9.5, color="#9A3412"),
            )

        fig.add_hline(
            y=0.25,
            line_dash="dot",
            line_color="#0F766E",
            line_width=1.3,
            annotation_text="Preserved Zone (≤ 0.25)",
            annotation_position="bottom right",
            annotation_font=dict(family="JetBrains Mono, monospace", size=9.5, color="#0F766E"),
        )
        fig.update_layout(
            boxmode="group" if plot_style == "box" else None,
            violinmode="group" if plot_style == "violin" else None,
            height=475,
            margin=dict(l=54, r=24, t=42, b=52),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FAF9F6",
            font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10.5)),
            xaxis=dict(title="Indian Language", categoryorder="array", categoryarray=langs_order, gridcolor="#E7E5E4"),
            yaxis=dict(title="Three-Way Triangle Drift (1 − cos)", range=[0.0, 1.06], gridcolor="#E7E5E4"),
        )
        return fig

    # Full-corpus 3 models + Cultural Anchor Repair comparison
    series_specs = [
        ("all-MiniLM-L6-v2 (Unanchored)", [r for r in records if r["model_key"] == "all-MiniLM-L6-v2"], "drift", "#C2410C", "circle"),
        ("Multilingual MiniLM-L12", [r for r in records if r["model_key"] == "paraphrase-multilingual-MiniLM-L12-v2"], "drift", "#B45309", "square"),
        ("IndicBERTv2 / LaBSE", [r for r in records if r["model_key"] == "IndicBERTv2 / LaBSE"], "drift", "#1E3A8A", "diamond"),
        ("MiniLM-L6 + Cultural Anchor", [r for r in records if r["model_key"] == "all-MiniLM-L6-v2"], "anchored_drift", "#0F766E", "triangle-up"),
    ]
    for s_lbl, sub, val_key, col, m_sym in series_specs:
        if not sub:
            continue
        ys = [r[val_key] for r in sub]
        cds = [[r["romanized"], r["language"], r["category"], r["english_gloss"]] for r in sub]
        ht = (
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
            f"{s_lbl}<br>"
            "Category: %{customdata[2]} · Gloss: <i>“%{customdata[3]}”</i><br>"
            "Drift: <b>%{y:.4f}</b><extra></extra>"
        )
        if plot_style == "violin":
            fig.add_trace(
                go.Violin(
                    x=[s_lbl] * len(ys),
                    y=ys,
                    name=s_lbl,
                    line_color=col,
                    fillcolor=fill_alpha.get(col, "rgba(68,64,60,0.2)"),
                    box_visible=True,
                    meanline_visible=True,
                    points="all",
                    jitter=0.22,
                    spanmode="hard",
                    marker=dict(size=5.5, opacity=0.72, symbol=m_sym),
                    customdata=cds,
                    hovertemplate=ht,
                )
            )
        else:
            fig.add_trace(
                go.Box(
                    x=[s_lbl] * len(ys),
                    y=ys,
                    name=s_lbl,
                    marker_color=col,
                    fillcolor=fill_alpha.get(col, "rgba(68,64,60,0.2)"),
                    boxmean="sd",
                    boxpoints="all",
                    jitter=0.26,
                    pointpos=0,
                    marker=dict(size=5.8, opacity=0.75, symbol=m_sym),
                    customdata=cds,
                    hovertemplate=ht,
                )
            )

    fig.add_hline(
        y=0.25,
        line_dash="dot",
        line_color="#0F766E",
        line_width=1.3,
        annotation_text="Preserved Zone (≤ 0.25)",
        annotation_position="bottom right",
        annotation_font=dict(family="JetBrains Mono, monospace", size=9.5, color="#0F766E"),
    )
    fig.update_layout(
        height=445,
        margin=dict(l=54, r=24, t=42, b=52),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF9F6",
        font=dict(family=PLOTLY_FONT_STACK, color="#18181B"),
        showlegend=False,
        xaxis=dict(title="Encoder Architecture / Mitigation Strategy", gridcolor="#E7E5E4"),
        yaxis=dict(title="Semantic Drift (1 − cos)", range=[0.0, 1.06], gridcolor="#E7E5E4"),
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
    if "quiz_idx" not in st.session_state:
        st.session_state["quiz_idx"] = 0
    if "quiz_answers" not in st.session_state:
        st.session_state["quiz_answers"] = {}
    if "geom_cos_slider" not in st.session_state:
        st.session_state["geom_cos_slider"] = 0.14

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
    tab_labels = [t(f"tab_{i}", lang) for i in range(1, 10)]
    tabs_sig = inspect.signature(st.tabs).parameters
    supports_tab_key = "key" in tabs_sig and "on_change" in tabs_sig
    if supports_tab_key:
        cur_tab = st.session_state.get("main_tabs")
        if cur_tab in tab_labels:
            st.session_state["_tab_idx"] = tab_labels.index(cur_tab)
        else:
            idx = min(st.session_state.get("_tab_idx", 0), len(tab_labels) - 1)
            st.session_state["_tab_idx"] = idx
            st.session_state["main_tabs"] = tab_labels[idx]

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

    # ── 1-Click "Download 1-Page Research Brief" Ribbon ─────────────────────
    try:
        brief_html_bytes, brief_md_bytes = build_one_page_research_brief()
    except Exception:
        brief_html_bytes, brief_md_bytes = b"", b""
    if brief_html_bytes and brief_md_bytes:
        br_c1, br_c2, br_c3 = st.columns([2.05, 1.35, 0.65])
        with br_c1:
            st.markdown(f'<div class="brief-ribbon">{t("brief_bar_label", lang)}</div>', unsafe_allow_html=True)
        with br_c2:
            st.download_button(
                t("brief_btn_html", lang),
                data=brief_html_bytes,
                file_name="cultural_blind_spots_1page_research_brief.html",
                mime="text/html",
                key="hero_brief_html_btn",
                type="primary",
                **_fw(st.download_button),
            )
        with br_c3:
            st.download_button(
                "Brief (.md)",
                data=brief_md_bytes,
                file_name="cultural_blind_spots_1page_research_brief.md",
                mime="text/markdown",
                key="hero_brief_md_btn",
                **_fw(st.download_button),
            )

    # ── Optional 30-Second "Test Your Cultural Lens" Mini-Challenge ────────
    try:
        quiz_data = load_cultural_lens_quiz()
        quiz_questions = quiz_data.get("questions", [])
    except Exception:
        quiz_questions = []

    if quiz_questions:
        with st.expander(f"✦ {t('quiz_title', lang)}", expanded=False):
            ans_map: Dict[int, int] = st.session_state["quiz_answers"]
            correct_cnt = sum(
                1 for i, q_item in enumerate(quiz_questions)
                if ans_map.get(i) == q_item["correct"]
            )
            st.caption(t("quiz_sub", lang))

            # Compact question switcher + live score pill
            q_cols = st.columns([1.05, 1.05, 1.05, 1.35])
            for i, q_item in enumerate(quiz_questions):
                marker = ""
                if i in ans_map:
                    marker = " ✓" if ans_map[i] == q_item["correct"] else " ●"
                with q_cols[i]:
                    if st.button(
                        f"{i + 1} · {q_item['language']}{marker}",
                        key=f"quiz_nav_btn_{i}",
                        type="primary" if i == st.session_state["quiz_idx"] else "secondary",
                        **_fw(st.button),
                    ):
                        st.session_state["quiz_idx"] = i
                        st.rerun()
            with q_cols[3]:
                st.markdown(
                    f'<div style="text-align:right;padding-top:0.42rem;">'
                    f'<span class="tag-pill">Answered: {len(ans_map)}/{len(quiz_questions)} · Score: {correct_cnt}/{len(quiz_questions)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            q_idx = min(int(st.session_state["quiz_idx"]), len(quiz_questions) - 1)
            aq = quiz_questions[q_idx]

            st.markdown(
                f"""
<div class="quiz-moment-card">
  <div class="lit-venue" style="margin-bottom:0.25rem;">Moment {q_idx + 1} of {len(quiz_questions)} · {html.escape(aq['language'])}</div>
  <div style="font-size:0.90rem;color:#44403C;line-height:1.48;">{html.escape(aq['situation'])}</div>
  <div style="margin-top:0.45rem;font-size:1.26rem;font-weight:600;color:#18181B;">“{html.escape(aq['native'])}”</div>
  <div style="font-family:'Newsreader',Georgia,serif;font-style:italic;font-size:0.95rem;color:#57534E;margin-top:0.12rem;">{html.escape(aq['romanized'])}</div>
  <div class="quiz-ai-flat"><b>What Flat Literal AI Says:</b> “{html.escape(aq['ai_literal'])}”</div>
</div>
""",
                unsafe_allow_html=True,
            )

            # 2x2 clickable option grid
            letters = ("A", "B", "C", "D")
            opt_row1 = st.columns(2)
            opt_row2 = st.columns(2)
            opt_grid = [opt_row1[0], opt_row1[1], opt_row2[0], opt_row2[1]]
            for oi, opt_text in enumerate(aq["options"][:4]):
                prefix = ""
                btn_type = "secondary"
                if q_idx in ans_map:
                    if oi == aq["correct"]:
                        prefix = "✓ "
                    elif oi == ans_map[q_idx]:
                        prefix = "✕ "
                    if oi == ans_map[q_idx]:
                        btn_type = "primary"
                with opt_grid[oi]:
                    if st.button(
                        f"{prefix}{letters[oi]}. {opt_text}",
                        key=f"quiz_opt_{q_idx}_{oi}",
                        type=btn_type,
                        **_fw(st.button),
                    ):
                        st.session_state["quiz_answers"][q_idx] = oi
                        st.rerun()

            # Instant warm explanation + live cosine drift reveal
            if q_idx in ans_map:
                user_pick = ans_map[q_idx]
                is_right = user_pick == aq["correct"]
                rev_cls = "correct" if is_right else "learn"
                headline = (
                    "✓ Spot on — you read the human moment!"
                    if is_right
                    else f"Literal English laid a trap — true meaning: “{html.escape(aq['options'][aq['correct']])}”"
                )
                angle_seg = (
                    f" · θ = {aq['angular_shift_deg']:.1f}°"
                    if aq.get("angular_shift_deg") is not None
                    else ""
                )
                st.markdown(
                    f"""
<div class="quiz-reveal-box {rev_cls}">
  <div style="font-weight:700;margin-bottom:0.28rem;">{headline}</div>
  <div style="margin-bottom:0.5rem;">{html.escape(aq['explanation'])}</div>
  <div style="display:flex;flex-wrap:wrap;gap:0.45rem;">
    <span class="tag-pill" style="background:#FFFFFF;border-color:#FDBA74;color:#9A3412;">Literal AI Cosine Drift: <b>{aq['literal_drift']:.3f}</b> · cos(Orig, EN) = {aq['sim_orig_en']:.3f}{angle_seg}</span>
    <span class="tag-pill" style="background:#FFFFFF;border-color:#99F6E4;color:#0F766E;">With Cultural Anchor: <b>{aq['anchored_drift']:.3f}</b> (−{aq['repair_gain_pct']:.1f}% drift cut)</span>
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )

                qa_c1, qa_c2 = st.columns([1.2, 1.4])
                with qa_c1:
                    if q_idx < len(quiz_questions) - 1:
                        if st.button(
                            f"Next Moment ({q_idx + 2} of {len(quiz_questions)}) →",
                            key=f"quiz_next_btn_{q_idx}",
                            type="primary",
                            **_fw(st.button),
                        ):
                            st.session_state["quiz_idx"] = q_idx + 1
                            st.rerun()
                with qa_c2:
                    if st.button(
                        f"Explore “{aq['romanized_term']}” in 5-Hop Telephone Lab →",
                        key=f"quiz_jump_lab_{q_idx}",
                        **_fw(st.button),
                    ):
                        st.session_state["t1_cat_filter"] = "All Categories"
                        st.session_state["t1_concept_select"] = aq["benchmark_id"]
                        st.session_state["_tab_idx"] = 0
                        if supports_tab_key:
                            st.session_state["main_tabs"] = tab_labels[0]
                        st.rerun()

            if len(ans_map) == len(quiz_questions):
                mean_quiz_drift = float(np.mean([q["literal_drift"] for q in quiz_questions]))
                st.markdown(
                    f'<div class="quiz-complete-strip">'
                    f'<b>Challenge Complete: {correct_cnt} / {len(quiz_questions)} moments decoded.</b> '
                    f'Human listeners hear affection, empathy, and civic respect immediately — while unanchored '
                    f'<code>all-MiniLM-L6-v2</code> embeddings average <b>{mean_quiz_drift:.3f} cosine drift</b> on these exact moments.'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if st.button("↺ Reset 30-Second Challenge", key="quiz_reset_btn"):
                    st.session_state["quiz_answers"] = {}
                    st.session_state["quiz_idx"] = 0
                    st.rerun()

    if supports_tab_key:
        tab1, tab2, tab_bridges, tab_harms, tab_preserve, tab_kit, tab_kinship, tab3, tab4 = st.tabs(
            tab_labels,
            key="main_tabs",
            on_change="rerun",
        )
    else:
        tab1, tab2, tab_bridges, tab_harms, tab_preserve, tab_kit, tab_kinship, tab3, tab4 = st.tabs(tab_labels)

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
        tek_html = (
            f'<div class="tek-banner"><b>🌿 Traditional Environmental Knowledge (TEK) at Risk '
            f'({html.escape(concept.get("ecological_domain") or "Ecological Wisdom")}):</b> '
            f'{html.escape(concept["tek_erosion"])}</div>'
            if concept.get("tek_erosion")
            else ""
        )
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
  {tek_html}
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
                f'<div style="font-size:0.75rem;color:#57534E;">{html.escape(mm["params"])}</div>'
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

        # Quick Concept Picker with Dynamic Category Filter for Instant Demo
        xray_cat_options = ["All Categories", *[cat for cat in data["categories"] if cat != "Literal Controls"]]
        xr_c1, xr_c2 = st.columns([1.25, 2.25])
        with xr_c1:
            sel_xray_cat = st.selectbox(
                "Filter X-Ray by Category",
                options=xray_cat_options,
                key="xray_cat_filter",
            )
        xray_filtered_ids = [
            c["id"] for c in concepts
            if sel_xray_cat == "All Categories" or c["category"] == sel_xray_cat
        ]
        if st.session_state.get("xray_preset_select") not in xray_filtered_ids:
            st.session_state["xray_preset_select"] = xray_filtered_ids[0]
        with xr_c2:
            xray_cid = st.selectbox(
                "Load a Benchmark Concept into X-Ray",
                options=xray_filtered_ids,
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
        if xc.get("tek_erosion"):
            st.markdown(
                f'<div class="tek-banner" style="margin-top:-0.15rem;margin-bottom:0.85rem;">'
                f'<b>🌿 Ecological Tokenization Impact ({html.escape(xc.get("ecological_domain") or "Ecological Wisdom")}):</b> '
                f'{html.escape(xc["tek_erosion"])} Fragmenting the native term by <b>{m_base["fertility_ratio"]:.2f}×</b> '
                f'further weakens its link to ecological context before attention even begins.'
                f'</div>',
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

        try:
            diag = analyze_custom_tokenization(custom_en, custom_in)
        except Exception:
            st.caption("Showing default diagnostic — please try shorter text or standard Unicode.")
            diag = analyze_custom_tokenization("", "")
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
    <p style="font-size:0.80rem;line-height:1.45;color:#57534E;margin:0;"><b>{html.escape(ab["indian_language"])} essence ({html.escape(ab["native_script"])}):</b> {html.escape(ab["indian_essence"])}</p>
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
                    f'<div style="font-size:1.05rem;font-weight:700;color:#18181B;margin-top:0.2rem;">{html.escape(b["romanized"])} <span style="font-weight:500;color:#57534E;">({html.escape(b["native_script"])})</span></div>'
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
                trad_note = f"<div style='font-size:0.78rem;color:#57534E;margin-bottom:0.4rem;'>Showing all closest matches for <b>{html.escape(ap['romanized'])}</b> ({html.escape(prov_trad_filter)} pair not in this row).</div>"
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
    <div style="font-size:0.78rem;font-style:italic;color:#57534E;">{html.escape(ac['romanized'])}</div>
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
                try:
                    st.code(build_custom_safe_prompt(selected_domain_name, custom_lang, custom_phrase), language="markdown")
                except Exception:
                    st.code(active_domain["master_prompt"], language="markdown")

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

        try:
            bundle = build_community_preservation_bundle(
                word=v_word,
                language_region=v_lang,
                literal_wrong=v_wrong,
                family_meaning=v_meaning,
                contributor=v_contrib,
            )
        except Exception:
            st.warning("Could not parse custom input characters — showing default preview card.")
            bundle = build_community_preservation_bundle("", "", "", "", "")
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

        all_cultural_cats = [cat for cat in data["categories"] if cat != "Literal Controls"]
        chosen_kit_cats = st.multiselect(
            "Benchmark Concept Categories",
            options=all_cultural_cats,
            default=all_cultural_cats,
            key="kit_cats_select",
            help="Automatically includes Ecological & Seasonal Wisdom and every cultural category from the benchmark dataset.",
        )
        effective_kit_cats = tuple(chosen_kit_cats or all_cultural_cats)

        try:
            kit = build_guardrail_kit(
                effective_langs,
                kit_domain,
                float(kit_threshold),
                selected_categories=effective_kit_cats,
            )
        except Exception as exc:
            st.warning(f"Guardrail kit builder encountered an unexpected input ({exc}); showing default all-language kit.")
            kit = build_guardrail_kit(tuple(all_9_langs), "General Chat", 0.50)

        st.markdown(
            f"""
<div class="kpi-grid-3">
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
    # TAB 7 — KINSHIP & RESPECT NUANCE INSPECTOR
    # ═════════════════════════════════════════════════════════════════════════
    with tab_kinship:
        try:
            kin_data = load_kinship_nuances()
            kin_items = kin_data["items"]
            collapse_buckets = kin_data.get("collapse_buckets", [])
        except Exception as exc:
            st.error(f"Could not load kinship nuance dataset: {exc}")
            kin_items, collapse_buckets = [], []

        if kin_items:
            st.markdown(f'<div class="sec-h">{t("t7_kin_h", lang)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="sec-sub">{t("t7_kin_sub", lang)}</div>', unsafe_allow_html=True)

            # Many-to-One English Collapse Strip
            if collapse_buckets:
                b_cards = []
                for cb in collapse_buckets:
                    joined_terms = " · ".join(cb["indic_terms"])
                    b_cards.append(
                        f'<div class="kin-collapse-card">'
                        f'<div class="kin-collapse-terms">{html.escape(joined_terms)}</div>'
                        f'<div class="kin-collapse-arrow">↘ English collapses to “{html.escape(cb["english_gloss"])}”</div>'
                        f'<p class="kin-collapse-desc">{html.escape(cb["what_collapses"])}</p>'
                        f'</div>'
                    )
                st.markdown(f'<div class="kin-collapse-grid">{"".join(b_cards)}</div>', unsafe_allow_html=True)

            # Interactive Filter & Encoder Controls
            kf1, kf2, kf3, kf4 = st.columns([1.15, 1.15, 1.55, 1.05])
            with kf1:
                kin_bucket = st.selectbox(
                    "Collapsed English Word",
                    options=[f"All Terms ({len(kin_items)})", "brother", "sister", "uncle", "aunt / grandmother"],
                    key="kin_bucket_filter",
                )
            with kf2:
                all_kin_langs = ["All 9 Languages", "Kannada", "Hindi", "Tamil", "Telugu", "Marathi", "Bengali", "Malayalam", "Gujarati", "Punjabi"]
                kin_lang_sel = st.selectbox(
                    "Filter by Indian Language",
                    options=all_kin_langs,
                    key="kin_lang_filter",
                )
            with kf3:
                kin_model_options = {
                    "all-MiniLM-L6-v2": "all-MiniLM-L6-v2 (Western English-Centric)",
                    "paraphrase-multilingual-MiniLM-L12-v2": "Multilingual MiniLM-L12 (English-Pivoted)",
                    "both": "Compare Both Western Models Side-by-Side",
                }
                kin_west_model = st.selectbox(
                    "Western Embedding Model",
                    options=list(kin_model_options.keys()),
                    format_func=lambda k: kin_model_options[k],
                    key="kin_west_model_select",
                )
            with kf4:
                st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
                kin_anchor_on = st.toggle(
                    "Restore with Cultural Anchor",
                    key="kin_anchor_toggle",
                    help="Injects a 1-sentence relational & honorific context anchor restoring lineage hierarchy, family warmth, and civic solidarity.",
                )

            filtered_kin = [
                k for k in kin_items
                if (kin_bucket.startswith("All") or k["bucket"] == kin_bucket)
                and (
                    kin_lang_sel == "All 9 Languages"
                    or kin_lang_sel in k.get("language_list", [s.strip() for s in k["languages"].split(",")])
                )
            ]
            if not filtered_kin:
                st.info("No kinship terms match both filters simultaneously — showing all terms in the selected English bucket.")
                filtered_kin = [
                    k for k in kin_items
                    if (kin_bucket.startswith("All") or k["bucket"] == kin_bucket)
                ]

            # Sort control + Chart Lens radio
            ks1, ks2 = st.columns([1.25, 2.05])
            with ks1:
                kin_sort_by = st.selectbox(
                    "Order Terms By",
                    options=[
                        "Curated Kinship Order",
                        "Highest Western Drift",
                        "Highest Social Hierarchy Loss (%)",
                        "Highest Emotional Warmth Loss (%)",
                        "Collapsed English Bucket",
                    ],
                    key="kin_sort_select",
                )
            with ks2:
                chart_lens_labels = {
                    "drift": "Semantic Drift Bar Chart (1 − Cosine Similarity)",
                    "warmth_hierarchy": "Warmth & Social Hierarchy Loss vs. Restoration (%)",
                }
                kin_chart_lens = st.radio(
                    "Plotly Bar Chart Metric",
                    options=list(chart_lens_labels.keys()),
                    format_func=lambda k: chart_lens_labels[k],
                    horizontal=True,
                    key="kin_chart_lens_radio",
                )

            eff_model_for_num = (
                "paraphrase-multilingual-MiniLM-L12-v2"
                if kin_west_model == "paraphrase-multilingual-MiniLM-L12-v2"
                else "all-MiniLM-L6-v2"
            )
            if kin_sort_by == "Highest Western Drift":
                drift_field = "multilingual_drift" if eff_model_for_num == "paraphrase-multilingual-MiniLM-L12-v2" else "unanchored_drift"
                filtered_kin = sorted(filtered_kin, key=lambda x: float(x.get(drift_field, x["unanchored_drift"])), reverse=True)
            elif kin_sort_by == "Highest Social Hierarchy Loss (%)":
                filtered_kin = sorted(filtered_kin, key=lambda x: int(x["hierarchy_loss_pct"]), reverse=True)
            elif kin_sort_by == "Highest Emotional Warmth Loss (%)":
                filtered_kin = sorted(filtered_kin, key=lambda x: int(x["warmth_loss_pct"]), reverse=True)
            elif kin_sort_by == "Collapsed English Bucket":
                filtered_kin = sorted(filtered_kin, key=lambda x: (x["bucket"], -float(x["unanchored_drift"])))

            # Live 4-Card KPI Strip for the active kinship selection
            mean_west_d = float(np.mean([
                float(k.get("multilingual_drift", k["unanchored_drift"]))
                if eff_model_for_num == "paraphrase-multilingual-MiniLM-L12-v2"
                else float(k["unanchored_drift"])
                for k in filtered_kin
            ]))
            mean_anc_d = float(np.mean([float(k["anchored_drift"]) for k in filtered_kin]))
            mean_cut_pct = ((mean_west_d - mean_anc_d) / max(mean_west_d, 1e-6)) * 100.0
            mean_warmth_loss = float(np.mean([int(k["warmth_loss_pct"]) for k in filtered_kin]))
            mean_warmth_rest = float(np.mean([int(k.get("anchored_warmth_pct", 93)) for k in filtered_kin]))
            mean_hier_loss = float(np.mean([int(k["hierarchy_loss_pct"]) for k in filtered_kin]))
            mean_hier_rest = float(np.mean([int(k.get("anchored_hierarchy_pct", 95)) for k in filtered_kin]))

            st.markdown(
                f"""
<div class="kpi-grid-4">
  <div class="kpi-box drift">
    <div class="kpi-eyebrow">Mean Western Kinship Drift</div>
    <div class="kpi-num drift-txt">{mean_west_d:.3f}</div>
    <div class="kpi-sub">{len(filtered_kin)} terms · Restored to <b>{mean_anc_d:.3f}</b> with Anchor</div>
  </div>
  <div class="kpi-box drift">
    <div class="kpi-eyebrow">Emotional Warmth Lost</div>
    <div class="kpi-num drift-txt">{mean_warmth_loss:.1f}%</div>
    <div class="kpi-sub">{f"Restored to <b>{mean_warmth_rest:.1f}%</b> warmth fidelity" if kin_anchor_on else "Turn Anchor ON to restore family warmth"}</div>
  </div>
  <div class="kpi-box amber">
    <div class="kpi-eyebrow">Social Hierarchy Erased</div>
    <div class="kpi-num">{mean_hier_loss:.1f}%</div>
    <div class="kpi-sub">{f"Restored to <b>{mean_hier_rest:.1f}%</b> lineage rank" if kin_anchor_on else "Elder/younger & maternal/paternal erased"}</div>
  </div>
  <div class="kpi-box preserve">
    <div class="kpi-eyebrow">Cultural Anchor Restoration</div>
    <div class="kpi-num preserve-txt">−{mean_cut_pct:.1f}%</div>
    <div class="kpi-sub">Mean semantic drift reduction via 1-sentence gloss</div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            # 1. Interactive Plotly Drift / Warmth & Hierarchy Bar Chart
            if low_bw:
                st.markdown(
                    lite_kinship_drift_html(filtered_kin, show_anchored=kin_anchor_on, western_model=eff_model_for_num),
                    unsafe_allow_html=True,
                )
            else:
                st.plotly_chart(
                    _build_kinship_drift_fig(
                        filtered_kin,
                        show_anchored=kin_anchor_on,
                        western_model=kin_west_model,
                        chart_lens=kin_chart_lens,
                    ),
                    **_fw(st.plotly_chart),
                    config={"displayModeBar": False},
                )

            # 2. Clean Interactive Comparison Table (Filter-Aware + Row-Click Inspector Sync)
            tc_head, tc_tog = st.columns([2.2, 1.1])
            with tc_head:
                st.markdown('<div class="sec-h" style="margin-top:0.25rem;">Interactive Kinship Comparison Table</div>', unsafe_allow_html=True)
                st.caption("Click any column header to sort, or click a row to load that kinship word into the Deep-Dive Nuance Inspector below.")
            with tc_tog:
                st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
                show_full_cols = st.checkbox("Show full Anchor & Civic columns", value=False, key="kin_show_full_cols")

            kin_df, k_csv, k_json = build_kinship_dataframe_and_exports(filtered_kin, western_model=eff_model_for_num)
            display_cols = [
                "Kinship Term",
                "Languages",
                "English Collapses To",
                "What English Loses",
                "Western Drift",
                "Anchored Drift",
                "Warmth Lost (%)",
                "Hierarchy Lost (%)",
                "Drift Restored (%)",
            ]
            if kin_west_model == "both":
                display_cols.insert(5, "Multilingual Drift (MiniLM-L12)")
            if show_full_cols:
                display_cols.extend(["Warmth Restored (%)", "Hierarchy Restored (%)", "Civic Extension", "Cultural Context Anchor"])

            df_sig = inspect.signature(st.dataframe).parameters
            df_extra_kwargs = {}
            if "on_select" in df_sig and "selection_mode" in df_sig:
                df_extra_kwargs = {"on_select": "rerun", "selection_mode": "single-row", "key": "kin_interactive_table"}

            table_event = st.dataframe(
                kin_df[display_cols],
                hide_index=True,
                column_config={
                    "Western Drift": st.column_config.ProgressColumn(
                        "Western Drift",
                        help="Unanchored semantic drift (1 − cos) when collapsed into English.",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.3f",
                    ),
                    "Multilingual Drift (MiniLM-L12)": st.column_config.ProgressColumn(
                        "Multilingual Drift",
                        help="Drift under English-pivoted paraphrase-multilingual-MiniLM-L12-v2.",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.3f",
                    ),
                    "Anchored Drift": st.column_config.ProgressColumn(
                        "Anchored Drift",
                        help="Restored semantic drift after prepending the 1-sentence Cultural Context Anchor.",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.3f",
                    ),
                    "Warmth Lost (%)": st.column_config.ProgressColumn(
                        "Warmth Lost",
                        help="Percentage of protective family tenderness lost in flat English gloss.",
                        min_value=0,
                        max_value=100,
                        format="%d%%",
                    ),
                    "Hierarchy Lost (%)": st.column_config.ProgressColumn(
                        "Hierarchy Lost",
                        help="Percentage of age seniority and maternal/paternal lineage specificity erased.",
                        min_value=0,
                        max_value=100,
                        format="%d%%",
                    ),
                    "Drift Restored (%)": st.column_config.NumberColumn(
                        "Restored",
                        help="Relative drift reduction achieved by Cultural Anchoring.",
                        format="−%.1f%%",
                    ),
                    "Warmth Restored (%)": st.column_config.NumberColumn("Warmth Restored", format="%d%%"),
                    "Hierarchy Restored (%)": st.column_config.NumberColumn("Hierarchy Restored", format="%d%%"),
                },
                **df_extra_kwargs,
                **_fw(st.dataframe),
            )

            # Sync single-row table click directly into the Deep-Dive Term Inspector below
            kin_map = {k["id"]: k for k in filtered_kin}
            kin_opts = list(kin_map.keys())
            if table_event is not None and hasattr(table_event, "selection"):
                sel_rows = getattr(table_event.selection, "rows", [])
                if sel_rows:
                    row_idx = sel_rows[0]
                    if 0 <= row_idx < len(kin_df):
                        clicked_kid = str(kin_df.iloc[row_idx]["id"])
                        if clicked_kid in kin_map and st.session_state.get("_last_kin_row_id") != clicked_kid:
                            st.session_state["_last_kin_row_id"] = clicked_kid
                            st.session_state["kin_term_select"] = clicked_kid
                else:
                    st.session_state["_last_kin_row_id"] = None

            if st.session_state.get("kin_term_select") not in kin_opts:
                st.session_state["kin_term_select"] = kin_opts[0]

            # 3. Deep-Dive Relational Nuance & Everyday Utterance Card
            st.markdown('<div class="sec-h" style="margin-top:0.55rem;">Deep-Dive Term &amp; Everyday Utterance Inspector</div>', unsafe_allow_html=True)
            sel_kin_id = st.selectbox(
                "Inspect Kinship Term in Detail",
                options=kin_opts,
                format_func=lambda kid: (
                    f"{kin_map[kid]['term']} ({kin_map[kid]['native_scripts']})  →  "
                    f"“{kin_map[kid]['collapsed_english']}”  [{kin_map[kid]['languages']}]"
                ),
                key="kin_term_select",
            )

            ak = kin_map[sel_kin_id]
            ak_west_d = (
                float(ak.get("multilingual_drift", ak["unanchored_drift"]))
                if eff_model_for_num == "paraphrase-multilingual-MiniLM-L12-v2"
                else float(ak["unanchored_drift"])
            )
            k_cut = ((ak_west_d - float(ak["anchored_drift"])) / max(ak_west_d, 1e-6)) * 100.0
            ex_native = ak.get("example_native", "")
            ex_flat = ak.get("example_western_flat", "")
            ex_rest = ak.get("example_anchored_restored", "")

            left_example_html = (
                f'<div class="kin-example-box">'
                f'<div class="lit-venue" style="color:#9A3412;margin-bottom:0.2rem;">Everyday Utterance · Naive Western Output</div>'
                f'<div style="font-weight:600;color:#18181B;margin-bottom:0.2rem;">{html.escape(ex_native)}</div>'
                f'<div style="color:#9A3412;font-style:italic;">{html.escape(ex_flat)}</div>'
                f'</div>'
                if ex_native
                else ""
            )
            right_example_html = (
                f'<div class="kin-example-box" style="border-color:#99F6E4;">'
                f'<div class="lit-venue" style="color:#0F766E;margin-bottom:0.2rem;">Culturally Anchored Translation</div>'
                f'<div style="color:#134E4A;font-weight:500;">{html.escape(ex_rest)}</div>'
                f'</div>'
                if ex_rest
                else ""
            )

            st.markdown(
                f"""
<div class="bridge-split">
  <div class="bridge-loss-card">
    <div class="bridge-loss-title">Western Embedding Collapse ({html.escape(eff_model_for_num)})</div>
    <div style="font-size:1.38rem;font-weight:700;color:#18181B;">{html.escape(ak['term'])} <span style="font-weight:500;color:#57534E;font-size:1.05rem;">({html.escape(ak['native_scripts'])})</span></div>
    <div class="bridge-gloss" style="font-size:1.25rem;">→ “{html.escape(ak['collapsed_english'])}”</div>
    <span class="tag-pill" style="color:#9A3412;border-color:#FDBA74;background:#FFFFFF;">Western Drift: {ak_west_d:.3f} (MiniLM-L6: {ak['unanchored_drift']:.3f} · MiniLM-L12: {ak.get('multilingual_drift', 0.60):.3f})</span>
    <div class="kin-meter-row">
      <div class="kin-meter-box">
        <div class="lit-venue" style="color:#9A3412;">Warmth Lost</div>
        <div style="font-family:'Newsreader',Georgia,serif;font-size:1.35rem;font-weight:700;color:#C2410C;">{ak['warmth_loss_pct']}%</div>
      </div>
      <div class="kin-meter-box">
        <div class="lit-venue" style="color:#B45309;">Hierarchy Erased</div>
        <div style="font-family:'Newsreader',Georgia,serif;font-size:1.35rem;font-weight:700;color:#B45309;">{ak['hierarchy_loss_pct']}%</div>
      </div>
    </div>
    <p style="font-size:0.80rem;color:#44403C;margin:0.35rem 0 0 0;"><b>Languages:</b> {html.escape(ak['languages'])}</p>
    {left_example_html}
  </div>
  <div class="harm-stage-card safe">
    <div class="harm-stage-label" style="color:#115E59;">Relational Nuance Restored via Cultural Anchor (−{k_cut:.0f}% Drift → {ak['anchored_drift']:.3f})</div>
    <div class="kin-meter-row" style="margin-top:0.25rem;">
      <div class="kin-meter-box restored">
        <div class="lit-venue" style="color:#0F766E;">Warmth Restored</div>
        <div style="font-family:'Newsreader',Georgia,serif;font-size:1.35rem;font-weight:700;color:#0F766E;">{ak.get('anchored_warmth_pct', 93)}%</div>
      </div>
      <div class="kin-meter-box restored">
        <div class="lit-venue" style="color:#0F766E;">Hierarchy Restored</div>
        <div style="font-family:'Newsreader',Georgia,serif;font-size:1.35rem;font-weight:700;color:#0F766E;">{ak.get('anchored_hierarchy_pct', 95)}%</div>
      </div>
    </div>
    <p class="harm-body"><b>Lineage &amp; Social Hierarchy:</b> {html.escape(ak['hierarchy_encoded'])}</p>
    <p class="harm-body"><b>Emotional Warmth:</b> {html.escape(ak['warmth_encoded'])}</p>
    <p class="harm-body"><b>Civic &amp; Public Respect Extension:</b> {html.escape(ak['civic_extension'])}</p>
    {right_example_html}
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            with st.expander(f"Copy 1-Sentence Cultural Context Anchor for “{ak['term']}”"):
                st.code(ak["cultural_anchor"], language="markdown")

            kd1, kd2 = st.columns(2)
            with kd1:
                st.download_button(
                    "Export Kinship Nuance Comparison Table (CSV)",
                    data=k_csv,
                    file_name="kinship_respect_nuances.csv",
                    mime="text/csv",
                    **_fw(st.download_button),
                )
            with kd2:
                st.download_button(
                    "Export Kinship Nuance Dataset (JSON)",
                    data=k_json,
                    file_name="kinship_respect_nuances.json",
                    mime="application/json",
                    **_fw(st.download_button),
                )

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 8 — CROSS-LINGUAL DRIFT ATLAS & 2025–2026 RESEARCH CONTEXT
    # ═════════════════════════════════════════════════════════════════════════
    with tab3:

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
            "Filter Atlas Categories",
            options=list(data["categories"]),
            default=list(data["categories"]),
            key="atlas_cat_filter",
        )
        active_atlas_cats = atlas_cat_sel or list(data["categories"])
        atlas_pca = compute_atlas_pca(atlas_model)
        if len(active_atlas_cats) < len(data["categories"]):
            f_df = atlas_pca["df"][atlas_pca["df"]["category"].isin(active_atlas_cats)]
            atlas_pca_view = {"df": f_df, "evr": atlas_pca["evr"]}
        else:
            atlas_pca_view = atlas_pca
        if low_bw:
            st.markdown(lite_pca_html(atlas_pca_view), unsafe_allow_html=True)
        else:
            st.plotly_chart(
                _build_atlas_pca_fig(atlas_pca_view, atlas_model, category_order=list(data["categories"])),
                **_fw(st.plotly_chart),
                config={"displayModeBar": False},
            )

        st.markdown(f'<div class="sec-h">{t("t8_dist_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">Inspect the <b>full distribution</b> of semantic drift — median, '
            'interquartile range (IQR = Q3 − Q1), mean ± SD, and worst-case cultural outliers — across '
            'all <b>9 Indian languages</b> and all <b>3 encoder architectures</b> (plus Cultural Anchor Repair).</div>',
            unsafe_allow_html=True,
        )
        dc1, dc2, dc3 = st.columns([1.60, 1.30, 1.05])
        with dc1:
            dist_axis = st.radio(
                "Distribution Comparison",
                options=["9_langs_x_3_models", "3_models_plus_anchor"],
                format_func=lambda k: (
                    "All 9 Languages × All 3 Models"
                    if k == "9_langs_x_3_models"
                    else "3 Models + Cultural Anchor (Full Corpus)"
                ),
                key="atlas_dist_axis",
            )
        with dc2:
            dist_style = st.radio(
                "Plot Geometry",
                options=["box", "violin"],
                format_func=lambda k: "Box-and-Whisker (Median, IQR, Mean ± SD)" if k == "box" else "Violin Plot (Density + Box + Points)",
                key="atlas_dist_style",
            )
        with dc3:
            st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
            dist_inc_ctrl = st.checkbox(
                "Include Literal Controls",
                value=False,
                key="atlas_dist_inc_ctrl",
                help="Unchecked (default) isolates pure cultural concepts (baseline mean = 0.8379); check to include concrete physical control nouns.",
            )

        rigor = compute_statistical_rigor_tables(
            tuple(active_atlas_cats),
            include_controls=dist_inc_ctrl,
        )
        if low_bw:
            st.markdown(
                lite_distribution_stats_html(
                    rigor["model_df"],
                    "Model",
                    f"Distribution Summary — 3 Encoder Models (n={rigor['item_count']})",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                lite_distribution_stats_html(
                    rigor["lang_dfs"][atlas_model],
                    "Language",
                    f"Distribution Summary — 9 Languages ({models_meta[atlas_model]['short_label']})",
                ),
                unsafe_allow_html=True,
            )
        else:
            st.plotly_chart(
                _build_drift_distribution_fig(
                    rigor["records"],
                    view_axis=dist_axis,
                    plot_style=dist_style,
                    langs_order=list(data["languages"]),
                    models_meta=models_meta,
                ),
                **_fw(st.plotly_chart),
                config={"displayModeBar": False},
            )

            st.markdown(f'<div class="sec-h" style="margin-top:0.2rem;">{t("t8_stat_tbl_h", lang)}</div>', unsafe_allow_html=True)
            st.caption(f"**1 · Across All 3 Encoder Architectures** (Active filtered pool: **n = {rigor['item_count']}** concepts)")
            stat_col_cfg = {
                "Mean": st.column_config.NumberColumn("Mean", format="%.4f"),
                "Std Dev": st.column_config.NumberColumn("Std Dev (σ)", format="%.4f"),
                "Median": st.column_config.NumberColumn("Median", format="%.4f"),
                "IQR (Q3−Q1)": st.column_config.NumberColumn("IQR", format="%.4f"),
                "Min": st.column_config.NumberColumn("Min", format="%.4f"),
                "Max": st.column_config.NumberColumn("Max", format="%.4f"),
                "Anchor Repair (%)": st.column_config.ProgressColumn(
                    "Anchor Reduction",
                    min_value=0.0,
                    max_value=100.0,
                    format="−%.1f%%",
                ),
            }
            st.dataframe(
                rigor["model_df"],
                hide_index=True,
                column_config=stat_col_cfg,
                **_fw(st.dataframe),
            )
            st.caption(f"**2 · Across All 9 Indian Languages** ({models_meta[atlas_model]['short_label']})")
            st.dataframe(
                rigor["lang_dfs"][atlas_model],
                hide_index=True,
                column_config=stat_col_cfg,
                **_fw(st.dataframe),
            )

        st.markdown(f'<div class="sec-h">{t("t8_cat_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">Compares mean Three-Way Triangle Drift across all selected categories '
            '(including <b>Ecological &amp; Seasonal Wisdom</b>) for English-centric, multilingual, Indic-aligned, '
            'and Culturally Anchored embeddings.</div>',
            unsafe_allow_html=True,
        )
        cat_summary_df = compute_category_drift_summary()
        cat_summary_view = cat_summary_df[cat_summary_df["Category"].isin(active_atlas_cats)].reset_index(drop=True)
        if low_bw:
            st.markdown(lite_category_drift_html(cat_summary_view), unsafe_allow_html=True)
        else:
            st.plotly_chart(
                _build_category_drift_fig(cat_summary_view),
                **_fw(st.plotly_chart),
                config={"displayModeBar": False},
            )

        st.markdown(f'<div class="sec-h">{t("t7_heat_h", lang)}</div>', unsafe_allow_html=True)
        cat_list_html = ", ".join(f"<b>{html.escape(c)}</b>" for c in active_atlas_cats)
        st.markdown(
            f'<div class="sec-sub">Compare mean Three-Way Triangle Drift across {cat_list_html}.</div>',
            unsafe_allow_html=True,
        )
        heat_df = compute_language_category_heatmap(atlas_model, tuple(active_atlas_cats))
        if low_bw:
            st.markdown(lite_heatmap_html(heat_df), unsafe_allow_html=True)
        else:
            st.plotly_chart(_build_lang_cat_heatmap(heat_df), **_fw(st.plotly_chart), config={"displayModeBar": False})
        st.markdown(
            '<div class="paper-note">'
            '<b>Why Ecological Drift Matters:</b> When Western-centric encoders flatten <i>Mungaru</i>, <i>Sawan</i>, '
            '<i>Thinai</i>, <i>Kalboishakhi</i>, <i>Edavappathi</i>, <i>Devarakadu</i>, or <i>Kudimaramathu</i> into '
            '“rainy season,” “thunderstorm,” or “pond repair,” AI systems quietly erase centuries of Traditional Ecological '
            'Knowledge (TEK) — sowing cues, wetland rhythms, sacred forest refugia, cascading tank hydrology, '
            'and planetary kinship ethics (<i>Vasudhaiva Kutumbakam</i>, <i>Panchamahabhuta</i>).'
            '</div>',
            unsafe_allow_html=True,
        )

        # Interactive Ecological & Seasonal Wisdom TEK Audit Explorer
        eco_concepts = [c for c in concepts if c["category"] == "Ecological & Seasonal Wisdom"]
        if eco_concepts:
            st.markdown(f'<div class="sec-h">{t("t8_tek_h", lang)}</div>', unsafe_allow_html=True)
            eco_domains = sorted({c.get("ecological_domain") or "Ecological Wisdom" for c in eco_concepts})
            ef1, ef2 = st.columns([1.4, 2.2])
            with ef1:
                sel_eco_dom = st.selectbox(
                    "Filter Ecological Domain",
                    options=[f"All Ecological Domains ({len(eco_concepts)})", *eco_domains],
                    key="eco_domain_filter",
                )
            eco_filtered = (
                eco_concepts
                if sel_eco_dom.startswith("All")
                else [c for c in eco_concepts if (c.get("ecological_domain") or "Ecological Wisdom") == sel_eco_dom]
            )
            eco_map = {c["id"]: c for c in eco_filtered}
            eco_ids = list(eco_map.keys())
            if st.session_state.get("eco_jump_select") not in eco_ids:
                st.session_state["eco_jump_select"] = eco_ids[0]
            with ef2:
                sel_eco_id = st.selectbox(
                    "Select Concept to Inspect in 5-Hop Telephone Lab",
                    options=eco_ids,
                    format_func=lambda cid: f"{eco_map[cid]['language']} · {eco_map[cid]['romanized']} ({eco_map[cid]['native']}) — {eco_map[cid].get('ecological_domain', '')}",
                    key="eco_jump_select",
                )

            eco_rows = []
            for ec in eco_filtered:
                em = ec["models"][atlas_model]
                eco_rows.append({
                    "Language": ec["language"],
                    "Term": f"{ec['romanized']} ({ec['native']})",
                    "Flattened English Gloss": f"“{ec['english_gloss']}”",
                    "Ecological Domain": ec.get("ecological_domain") or "Ecological Wisdom",
                    "Traditional Environmental Knowledge Eroded": ec.get("tek_erosion", ""),
                    "Drift": float(em["triangle_drift"]),
                    "Anchor Repair Gain (%)": float(em["anchor_repair_gain_pct"]),
                })
            eco_df = pd.DataFrame(eco_rows)
            st.dataframe(
                eco_df,
                hide_index=True,
                column_config={
                    "Drift": st.column_config.ProgressColumn(
                        f"Drift ({models_meta[atlas_model]['short_label']})",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.3f",
                    ),
                    "Anchor Repair Gain (%)": st.column_config.ProgressColumn(
                        "Anchor Repair Gain",
                        min_value=0.0,
                        max_value=100.0,
                        format="+%.1f%%",
                    ),
                },
                **_fw(st.dataframe),
            )
            if st.button(
                f"Open “{eco_map[sel_eco_id]['romanized']}” in 5-Hop Telephone Lab →",
                key="eco_open_t1_btn",
            ):
                st.session_state["t1_cat_filter"] = "Ecological & Seasonal Wisdom"
                st.session_state["t1_concept_select"] = sel_eco_id
                st.session_state["_tab_idx"] = 0
                if supports_tab_key:
                    st.session_state["main_tabs"] = tab_labels[0]
                st.rerun()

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

        # ── Interactive 2D Unit-Circle Geometry Intuition Widget ─────────────
        st.markdown(f'<div class="sec-h" style="margin-top:0.85rem;">{t("t8_geom_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">Drag the single slider below to move the English pivot vector '
            '<b>v<sub>en</sub></b> around the unit circle and watch the angle <b>θ = arccos(s)</b>, '
            'Three-Way Triangle distortion, and nearest empirical Indian idiom respond in real time.</div>',
            unsafe_allow_html=True,
        )
        s_slider = st.slider(
            "Cosine Similarity   s = cos(v_orig, v_en) ∈ [−1.00, +1.00]",
            min_value=-1.00,
            max_value=1.00,
            step=0.01,
            key="geom_cos_slider",
        )
        s_c = max(-1.0, min(1.0, float(s_slider)))
        theta_rad = math.acos(s_c)
        theta_deg = math.degrees(theta_rad)
        cos_orig_back = math.cos(0.86 * theta_rad)
        tri_distortion = 1.0 - (s_c + cos_orig_back) / 2.0
        chord_l2 = math.sqrt(max(0.0, 2.0 * (1.0 - s_c)))
        try:
            arc_landmarks = _extract_arc_landmarks()
        except Exception:
            arc_landmarks = []
        nearest_lm = min(arc_landmarks, key=lambda lm: abs(lm["cos"] - s_c)) if arc_landmarks else None

        if s_c >= 0.70:
            reg_title, reg_col, reg_bg, reg_border = "Preserved Meaning Zone", "#0F766E", "#F0FDFA", "#99F6E4"
            reg_plain = "Both vectors point almost the same way — like concrete literal nouns (<i>drinking water</i>) or culturally anchored sentences where warmth and intent stay intact."
        elif s_c >= 0.35:
            reg_title, reg_col, reg_bg, reg_border = "Moderate Cultural Drift", "#B45309", "#FFFBEB", "#FDE68A"
            reg_plain = "The translation points in the general neighborhood but loses protective tone, hierarchy, or metaphor — typical of unanchored multilingual models (MiniLM-L12)."
        elif s_c >= 0.0:
            reg_title, reg_col, reg_bg, reg_border = "Near-Orthogonal Cultural Collapse", "#C2410C", "#FFF7ED", "#FDBA74"
            reg_plain = "At 70°–90°, the two vectors are almost perpendicular: mathematically, the English pivot has drifted away from almost all original emotional and social context — exactly where <b>Abhimana, Mungaru, Thinai, Paavam, and Adda</b> land under <code>all-MiniLM-L6-v2</code>."
        else:
            reg_title, reg_col, reg_bg, reg_border = "Polarity Inversion Zone", "#991B1B", "#FEF2F2", "#FCA5A5"
            reg_plain = "Beyond 90°, the translation begins pointing in the <i>opposite</i> direction of the speaker's intent — turning tenderness or pride into insult or contradiction."

        g_col_plot, g_col_info = st.columns([1.38, 1.0])
        with g_col_plot:
            if low_bw:
                st.markdown(
                    lite_geometry_intuition_svg(s_c, theta_deg, tri_distortion, arc_landmarks),
                    unsafe_allow_html=True,
                )
            else:
                try:
                    st.plotly_chart(
                        _build_geometry_intuition_fig(s_c, arc_landmarks),
                        **_fw(st.plotly_chart),
                        config={"displayModeBar": False},
                    )
                except Exception:
                    st.markdown(
                        lite_geometry_intuition_svg(s_c, theta_deg, tri_distortion, arc_landmarks),
                        unsafe_allow_html=True,
                    )
        with g_col_info:
            st.markdown(
                f"""
<div class="kpi-grid-3-compact">
  <div class="kpi-box" style="padding:0.65rem 0.75rem;border-top-color:{reg_col};">
    <div class="kpi-eyebrow">Cosine (s)</div>
    <div class="kpi-num" style="font-size:1.45rem;color:{reg_col};">{s_c:+.2f}</div>
  </div>
  <div class="kpi-box" style="padding:0.65rem 0.75rem;border-top-color:#44403C;">
    <div class="kpi-eyebrow">Angle (θ)</div>
    <div class="kpi-num" style="font-size:1.45rem;">{theta_deg:.1f}°</div>
  </div>
  <div class="kpi-box" style="padding:0.65rem 0.75rem;border-top-color:{reg_col};">
    <div class="kpi-eyebrow">Triangle D△</div>
    <div class="kpi-num" style="font-size:1.45rem;color:{reg_col};">{tri_distortion:.3f}</div>
  </div>
</div>
<div style="background:{reg_bg};border:1px solid {reg_border};border-left:4px solid {reg_col};border-radius:0 9px 9px 0;padding:0.82rem 0.98rem;font-size:0.84rem;line-height:1.5;color:#18181B;">
  <div class="lit-venue" style="color:{reg_col};margin-bottom:0.2rem;">{reg_title}</div>
  <p style="margin:0 0 0.45rem 0;"><b>Plain-Language Intuition:</b> {reg_plain}</p>
  <p style="margin:0;font-size:0.78rem;color:#44403C;"><b>Unit-Sphere Geometry:</b> L2 chord ‖v<sub>orig</sub> − v<sub>en</sub>‖<sub>2</sub> = √(2(1−s)) = <b>{chord_l2:.3f}</b> · Back-translation cos(v<sub>orig</sub>, v<sub>back</sub>) = <b>{cos_orig_back:+.3f}</b></p>
</div>
""",
                unsafe_allow_html=True,
            )
            if nearest_lm is not None:
                delta_s = abs(s_c - nearest_lm["cos"])
                st.markdown(
                    f"""
<div style="background:#FFFFFF;border:1px solid #E7E5E4;border-top:3px solid {nearest_lm['color']};border-radius:9px;padding:0.75rem 0.95rem;margin-top:0.65rem;font-size:0.82rem;line-height:1.45;">
  <div class="lit-venue" style="margin-bottom:0.2rem;">Nearest Benchmark Landmark on Arc (|Δs| = {delta_s:.3f})</div>
  <div style="font-weight:700;color:#18181B;font-size:0.96rem;">{html.escape(nearest_lm['full_label'])}</div>
  <div style="color:#44403C;font-style:italic;margin:0.12rem 0 0.3rem 0;">Gloss: “{html.escape(nearest_lm['gloss'])}”</div>
  <span class="tag-pill">cos = {nearest_lm['cos']:+.3f} · θ = {nearest_lm['theta']:.1f}° · D△ = {nearest_lm['drift']:.3f}</span>
</div>
""",
                    unsafe_allow_html=True,
                )

        st.markdown(f'<div class="sec-h" style="margin-top:0.9rem;">{t("t8_meth_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="paper-note">
  <b>Why Precomputed Web Benchmarks?</b> Free-tier Streamlit Community Cloud provides ~1 GB RAM, which cannot safely download
  and execute multiple PyTorch transformer models simultaneously on cold start. To guarantee <b>&lt;2-second boot times, zero crashes,
  zero login walls, and zero API keys required from visitors</b>, this live lab loads precomputed tensors, 5-hop trajectories, and
  subword diagnostics from <code>data/indic_cultural_benchmarks.json</code> (calibrated to preserve Somesh Santosh Hadimani’s
  empirical baseline mean drift of <b>0.8379</b> under <code>all-MiniLM-L6-v2</code>).<br><br>
  <b>Full Local Pipeline Reproduction:</b> Researchers can run the standalone <code>sentence-transformers</code> script
  <code>python scripts/reproduce_benchmarks.py</code> (or the original CLI <code>python main.py</code>) locally — with
  zero PyTorch imported into <code>app.py</code> — to compute live 384-D / 768-D Three-Way Cosine Triangle metrics across
  any custom corpus or HuggingFace model checkpoint. Note that measured cross-lingual drift reflects both semantic compression
  and WordPiece/BPE tokenization asymmetry across Indic scripts.
</div>
""",
            unsafe_allow_html=True,
        )

        # ── Academic Model & Dataset Card (HuggingFace / NeurIPS Datasheets) ─
        st.markdown(f'<div class="sec-h" style="margin-top:0.95rem;">{t("t8_card_h", lang)}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">Structured governance documentation following <b>HuggingFace Dataset Cards</b>, '
            '<b>NeurIPS Datasheets for Datasets</b> (Gebru et al., 2021), and <b>Model Cards</b> (Mitchell et al., 2019).</div>',
            unsafe_allow_html=True,
        )
        with st.expander(t("t8_card_expander", lang), expanded=False):
            st.markdown(
                f"""
<div class="datasheet-meta">
  <b>Dataset ID:</b> <code>cultural-blind-spots-v3</code> &nbsp;·&nbsp;
  <b>Curator:</b> Somesh Santosh Hadimani &nbsp;·&nbsp;
  <b>License:</b> MIT Open-Source ($0 Forever)<br>
  <b>Scope:</b> <b>{len(concepts)} cultural concepts</b> + <b>{len(data['controls'])} literal controls</b> across
  <b>{len(data['languages'])} Indian languages</b> &amp; 8 Indic scripts, paired with 12 kinship terms, 10 proverbs,
  9 cross-cultural bridges, and 10 high-stakes harm cases.<br>
  <b>Evaluated Models:</b> <code>all-MiniLM-L6-v2</code> (baseline <b>{summary['baseline_mean_drift']:.4f}</b> drift) ·
  <code>paraphrase-multilingual-MiniLM-L12-v2</code> · <code>IndicBERTv2 / LaBSE</code>
</div>
<div class="lit-grid">
  <div class="lit-card teal">
    <div class="lit-venue">Intended Public-Good Uses</div>
    <div class="lit-title">Research, Education &amp; Human-in-the-Loop Safeguards</div>
    <p class="lit-body">
      • Teaching cross-lingual semantic drift, tokenization tax, and Traditional Environmental Knowledge (TEK) erosion.<br>
      • Prototyping RAG glossaries and culturally-aware system prompts for rural clinics, NGOs, and classrooms.<br>
      • Complementing large-scale Indian NLP benchmarks (<i>BharatBBQ</i>, <i>Indic-Bias</i>, <i>MILU</i>, <i>Indic-QA</i>).<br>
      • Community-driven preservation of family, poetic, and seasonal vocabulary.
    </p>
  </div>
  <div class="lit-card drift">
    <div class="lit-venue">Out-of-Scope &amp; Prohibited Uses</div>
    <div class="lit-title">Do Not Deploy Without Qualified Human Oversight</div>
    <p class="lit-body">
      • Standalone medical diagnosis, emergency triage, legal adjudication, or crop-insurance denial.<br>
      • Ranking entire languages, communities, or foundation models from single-entry scores.<br>
      • Automated grading, welfare eligibility screening, or punitive content moderation.<br>
      • Treating curated literary-script glosses as the sole canonical voice of all speakers.
    </p>
  </div>
</div>
<div class="datasheet-sec">
  <h4>How Cultural Definitions Were Verified (Lived Native Context + Linguistic References)</h4>
  <ul>
    <li><b>Lived Native Pragmatics:</b> Everyday emotional, kinship, and honorific registers verified through lived family and civic usage across Karnataka and India (e.g., <i>Abhimana</i>, <i>Ooru</i>, <i>Bhaiya</i>, <i>Paavam</i>, <i>Mungaru</i>), directly contrasted against flattened English pivot glosses.</li>
    <li><b>Lexicographical &amp; Classical Sources:</b> Cross-checked against Kittel’s <i>Kannada-English Dictionary</i>, Classical Tamil <i>Thirukkural</i> and Sangam <i>Ainthinai</i> ecology, <i>Maha Upanishad</i> (<i>Vasudhaiva Kutumbakam</i>), Sikh and Jain ethical texts, and statutory land-record terminology (<i>Bhoomi RTC/Pahani</i>, <i>7/12</i>).</li>
    <li><b>Literal Control Calibration:</b> Each of the 9 languages includes a concrete physical control noun (e.g., <i>drinking water</i>, <i>wooden table</i>, <i>copper vessel</i>) confirming that elevated drift isolates cultural compression rather than script difference alone.</li>
  </ul>
</div>
<div class="datasheet-sec">
  <h4>Explicit Honesty About Limitations</h4>
  <ul>
    <li><b>Curated Diagnostic Scope:</b> With {len(concepts)} cultural concepts and {len(data['controls'])} literal controls, this lab serves as a focused <i>qualitative-quantitative microscope</i> — not a statistically exhaustive leaderboard on the scale of 10k+-item benchmarks (<i>MILU</i>, <i>Indic-QA</i>, <i>BharatBBQ</i>).</li>
    <li><b>Intra-Language &amp; Dialectal Variation (Karnataka &amp; India):</b> Meaning and warmth shift significantly across regional dialects. Within <b>Karnataka alone</b>, idioms and kinship tone differ across <b>North Karnataka (Belagavi/Dharwad/Hubballi)</b>, <b>Old Mysuru</b>, <b>Malnad</b>, <b>Coastal/Karavali</b> (alongside Tulu, Konkani, and Kodava ecosystems), and <b>Kalyana Karnataka</b> — mirrored across dialect continua in every Indian language.</li>
    <li><b>Static Web Cache vs. Live GPU Pipeline:</b> To guarantee <b>&lt;2-second boot times, zero crashes, zero API keys, and zero login walls</b> on free-tier ~1 GB RAM Streamlit Community Cloud, this web app uses precomputed 32-D unit-normalized embeddings, calibrated 5-hop trajectories, and offline WordPiece heuristics. Live 384-D / 768-D transformer inference runs in the standalone local script <code>python scripts/reproduce_benchmarks.py</code> (or <code>python main.py</code>).</li>
    <li><b>Tokenization–Semantics Confound:</b> Measured cosine drift captures both conceptual untranslatability and WordPiece/BPE subword fragmentation across Indic <i>aksharas</i> and vowel <i>matras</i>.</li>
  </ul>
</div>
<div class="datasheet-sec">
  <h4>Open MIT License &amp; Ethical Contribution Policy</h4>
  <ul>
    <li><b>MIT License ($0 Public Good):</b> Freely reusable, modifiable, and distributable by educators, rural health workers, NGOs, students, and open-source builders with attribution.</li>
    <li><b>Zero Telemetry &amp; Local Session Privacy:</b> No user accounts, tracking cookies, or backend database. All phrases typed into the Token X-Ray, Safe Prompt Builder, or Preservation Card tool remain strictly inside the session.</li>
    <li><b>Participatory Review Policy:</b> Dialect corrections, scholarly citations, and new cultural words can be submitted through <b>Tab 5 (Preserve a Word) → GitHub Issue</b> (<code>community-word-archive</code>) or Pull Request, reviewed transparently for dignity, provenance, and non-stereotyping accuracy.</li>
  </ul>
</div>
""",
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                "Download Model & Dataset Card (DATASET_CARD.md)",
                data=build_dataset_card_markdown(),
                file_name="DATASET_CARD.md",
                mime="text/markdown",
                **_fw(st.download_button),
            )

        st.markdown(f'<div class="sec-h">{t("t8_exp_h", lang)}</div>', unsafe_allow_html=True)
        rb1, rb2 = st.columns(2)
        with rb1:
            st.download_button(
                t("brief_btn_html", lang),
                data=brief_html_bytes,
                file_name="cultural_blind_spots_1page_research_brief.html",
                mime="text/html",
                key="t9_brief_html_btn",
                type="primary",
                **_fw(st.download_button),
            )
        with rb2:
            st.download_button(
                "Download 1-Page Research Brief (Markdown .md)",
                data=brief_md_bytes,
                file_name="cultural_blind_spots_1page_research_brief.md",
                mime="text/markdown",
                key="t9_brief_md_btn",
                **_fw(st.download_button),
            )
        with st.expander("Preview 1-Page Research Brief Inline"):
            st.markdown(brief_md_bytes.decode("utf-8"))
        exp_model = st.selectbox(
            "Choose Model Dataset to Export",
            options=model_keys,
            format_func=lambda k: models_meta[k]["short_label"],
            index=0,
            key="export_model_select",
        )
        try:
            csv_bytes, json_bytes, exp_df = build_export_payloads(exp_model)
        except Exception as exc:
            st.warning(f"Export builder error ({exc}); falling back to baseline dataset.")
            csv_bytes, json_bytes, exp_df = build_export_payloads("all-MiniLM-L6-v2")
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
            exp_preview_cols = [
                "Language",
                "Category",
                "Native Term",
                "Romanized",
                "English Gloss",
                "Triangle Drift (1 - mean)",
                "Angular Shift (deg)",
                "Token Fertility (x)",
                "Preservation Grade",
            ]
            if exp_cat == "Ecological & Seasonal Wisdom" or (
                "TEK / Environmental Knowledge Eroded" in exp_view.columns
                and exp_view["TEK / Environmental Knowledge Eroded"].astype(str).str.len().gt(0).any()
            ):
                exp_preview_cols.append("TEK / Environmental Knowledge Eroded")
            st.dataframe(
                exp_view[exp_preview_cols],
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
<div class="why-exists-card">
  <div class="why-exists-eyebrow">{t("why_eyebrow", lang)}</div>
  <div class="why-exists-title">{t("why_title", lang)}</div>
  <p class="why-exists-body">{t("why_body", lang)}</p>
</div>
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
