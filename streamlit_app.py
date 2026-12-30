"""
streamlit_app.py — Cross-Lingual Semantic Drift Auditor
Research-grade interactive NLP audit tool evaluating how English-centric vs.
multilingual sentence embedding models represent Indian cultural idioms,
philosophical terms, and parallel cross-lingual sentences.

Designed for instant zero-login, zero-API-key execution on Streamlit Community Cloud.
"""

from __future__ import annotations

import html
import inspect
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from drift_auditor import (
    classify_drift,
    compute_audit_metrics,
    embed_custom_sentences,
    get_category_drift_comparison,
    get_corpus_dataframe,
    get_live_encoder_status,
    load_benchmark_store,
)

st.set_page_config(
    page_title="Cross-Lingual Semantic Drift Auditor",
    page_icon="∑",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _full_width_kwargs(fn) -> dict:
    """Return version-safe full-width kwarg with zero deprecation warnings."""
    params = inspect.signature(fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


# ── Minimalist Academic CSS ──────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:wght@600;700&family=JetBrains+Mono:wght@400;500;600&family=Noto+Sans+Devanagari:wght@400;600&family=Noto+Sans+Kannada:wght@400;600&family=Noto+Sans+Tamil:wght@400;600&family=Noto+Sans+Telugu:wght@400;600&display=swap');

:root {
    --ink: #0f172a;
    --ink-muted: #475569;
    --ink-subtle: #64748b;
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --accent: #1e3a8a;
    --accent-soft: #eff6ff;
    --drift-red: #b91c1c;
    --drift-amber: #b45309;
    --drift-green: #15803d;
}

html, body, [class*="css"] {
    font-family: 'Inter', 'Noto Sans Devanagari', 'Noto Sans Kannada', 'Noto Sans Tamil', 'Noto Sans Telugu', sans-serif;
    color: var(--ink);
}

/* Hide default Streamlit clutter */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stDecoration"] { display: none; }
.stAppDeployButton { display: none; }

.stApp {
    background-color: var(--bg);
}

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Hero Banner */
.hero-wrap {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.75rem 2rem 1.5rem 2rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.hero-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin-bottom: 0.65rem;
}
.eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--accent);
    background: var(--accent-soft);
    border: 1px solid #bfdbfe;
    border-radius: 999px;
    padding: 0.25rem 0.75rem;
}
.mode-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    color: #334155;
    background: #f1f5f9;
    border: 1px solid var(--border-strong);
    border-radius: 999px;
    padding: 0.24rem 0.75rem;
}
.hero-title {
    font-family: 'Source Serif 4', Georgia, serif;
    font-size: 2.15rem;
    font-weight: 700;
    line-height: 1.18;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 0.15rem 0 0.5rem 0;
}
.hero-subtitle {
    font-size: 0.98rem;
    line-height: 1.6;
    color: var(--ink-muted);
    max-width: 900px;
    margin: 0;
}

/* KPI Summary Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin: 0.9rem 0 1.4rem 0;
}
@media (max-width: 820px) {
    .kpi-grid { grid-template-columns: 1fr; }
}
.kpi-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-top: 3px solid var(--accent);
    border-radius: 12px;
    padding: 1.15rem 1.35rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.kpi-card.kpi-drift { border-top-color: #b91c1c; }
.kpi-card.kpi-pair { border-top-color: #0f766e; }
.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--ink-subtle);
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-family: 'Inter', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.025em;
    color: var(--ink);
    line-height: 1.15;
}
.kpi-value.pair-val {
    font-size: 1.35rem;
    line-height: 1.35;
}
.kpi-note {
    font-size: 0.80rem;
    color: var(--ink-muted);
    margin-top: 0.38rem;
    line-height: 1.4;
}
.sev-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    padding: 0.12rem 0.5rem;
    border-radius: 999px;
    margin-left: 0.4rem;
    vertical-align: middle;
}

/* Academic Cards */
.paper-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem 1.45rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.paper-card-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}
.paper-phrase {
    font-size: 1.32rem;
    font-weight: 600;
    color: var(--ink);
    font-family: 'Noto Sans Kannada', 'Noto Sans Devanagari', 'Noto Sans Tamil', 'Noto Sans Telugu', 'Inter', sans-serif;
}
.cat-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    color: var(--accent);
    background: var(--accent-soft);
    border: 1px solid #bfdbfe;
    border-radius: 999px;
    padding: 0.18rem 0.6rem;
}
.paper-gloss {
    font-size: 0.90rem;
    color: var(--ink-muted);
    margin-bottom: 0.55rem;
}
.paper-context {
    font-size: 0.89rem;
    line-height: 1.58;
    color: #334155;
    margin: 0;
}

.section-title {
    font-family: 'Source Serif 4', Georgia, serif;
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--ink);
    margin: 0.4rem 0 0.25rem 0;
}
.section-caption {
    font-size: 0.86rem;
    color: var(--ink-muted);
    margin-bottom: 0.75rem;
}

/* Styled Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.3rem;
    margin-bottom: 1.15rem;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Inter', sans-serif;
    font-size: 0.90rem;
    font-weight: 600;
    color: var(--ink-muted);
    border-radius: 7px;
    padding: 0.5rem 1.05rem;
    height: auto;
}
.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: #ffffff !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Subtle note box */
.callout-note {
    background: #f8fafc;
    border-left: 3px solid var(--accent);
    border-top: 1px solid var(--border);
    border-right: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    border-radius: 0 10px 10px 0;
    padding: 0.95rem 1.2rem;
    font-size: 0.88rem;
    line-height: 1.58;
    color: #334155;
    margin: 0.6rem 0 1rem 0;
}
.callout-warn {
    background: #fffbeb;
    border-left: 3px solid #b45309;
    border-top: 1px solid #fde68a;
    border-right: 1px solid #fde68a;
    border-bottom: 1px solid #fde68a;
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.25rem;
    font-size: 0.88rem;
    line-height: 1.6;
    color: #451a03;
    margin: 0.6rem 0 1rem 0;
}

.metric-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.75rem 0 1rem 0;
}
@media (max-width: 720px) {
    .metric-strip { grid-template-columns: 1fr; }
}
.metric-mini {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.85rem 1rem;
}
.metric-mini-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-subtle);
}
.metric-mini-val {
    font-size: 1.25rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    margin-top: 0.15rem;
}

.footer-note {
    text-align: center;
    font-size: 0.78rem;
    color: var(--ink-subtle);
    border-top: 1px solid var(--border);
    padding-top: 1.1rem;
    margin-top: 2rem;
}
</style>
""",
    unsafe_allow_html=True,
)


def _render_kpi_cards(audit: dict) -> None:
    mean_cos = audit["mean_cosine_similarity"]
    drift_idx = audit["semantic_drift_index"]
    pw_cos = audit["pairwise_mean_cosine_similarity"]
    la, lb, pair_drift, pair_sim = audit["highest_drift_pair"]
    sev_label, sev_fg, sev_bg = classify_drift(drift_idx)

    st.markdown(
        f"""
<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Mean Cosine Similarity</div>
    <div class="kpi-value">{mean_cos:.3f}</div>
    <div class="kpi-note">
      English anchor ↔ Indic sentences &nbsp;·&nbsp; All-pair mean: <b>{pw_cos:.3f}</b>
    </div>
  </div>
  <div class="kpi-card kpi-drift">
    <div class="kpi-label">Semantic Drift Index (1 − cos)</div>
    <div class="kpi-value">{drift_idx:.3f}<span class="sev-badge" style="color:{sev_fg};background:{sev_bg};">{sev_label}</span></div>
    <div class="kpi-note">
      0.000 = identical vector alignment &nbsp;·&nbsp; 1.000 = orthogonal collapse
    </div>
  </div>
  <div class="kpi-card kpi-pair">
    <div class="kpi-label">Highest-Drift Language Pair</div>
    <div class="kpi-value pair-val">{html.escape(la)} ↔ {html.escape(lb)}</div>
    <div class="kpi-note">
      Drift: <b>{pair_drift:.3f}</b> &nbsp;·&nbsp; Cosine similarity: <b>{pair_sim:.3f}</b>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def _build_heatmap_figure(audit: dict, labels: List[str], texts: List[str]) -> go.Figure:
    sim = audit["sim_matrix"]
    drift = audit["drift_matrix"]
    n = len(labels)

    customdata = []
    text_annot = []
    for i in range(n):
        cd_row = []
        tx_row = []
        for j in range(n):
            p_a = (texts[i][:55] + "…") if len(texts[i]) > 55 else texts[i]
            p_b = (texts[j][:55] + "…") if len(texts[j]) > 55 else texts[j]
            cd_row.append([labels[i], labels[j], p_a, p_b, float(drift[i, j])])
            tx_row.append(f"{sim[i, j]:.2f}")
        customdata.append(cd_row)
        text_annot.append(tx_row)

    fig = go.Figure(
        data=go.Heatmap(
            z=sim,
            x=labels,
            y=labels,
            text=text_annot,
            texttemplate="%{text}",
            textfont={"family": "JetBrains Mono, monospace", "size": 12},
            customdata=customdata,
            colorscale=[
                [0.0, "#fee2e2"],
                [0.25, "#fef3c7"],
                [0.50, "#dbeafe"],
                [0.75, "#3b82f6"],
                [1.0, "#1e3a8a"],
            ],
            zmin=0.0,
            zmax=1.0,
            colorbar={
                "title": {"text": "Cosine<br>Sim.", "font": {"size": 11, "color": "#334155"}},
                "tickvals": [0.0, 0.25, 0.5, 0.75, 1.0],
                "tickfont": {"size": 11, "color": "#334155"},
                "thickness": 14,
                "len": 0.9,
            },
            hovertemplate=(
                "<b>%{customdata[0]} ↔ %{customdata[1]}</b><br>"
                "Cosine Similarity: <b>%{z:.4f}</b><br>"
                "Semantic Drift (1−cos): <b>%{customdata[4]:.4f}</b><br>"
                "<span style='color:#64748b'>%{customdata[2]}</span><br>"
                "<span style='color:#64748b'>%{customdata[3]}</span>"
                "<extra></extra>"
            ),
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        height=440,
        margin=dict(l=70, r=30, t=24, b=48),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, sans-serif", color="#0f172a"),
        xaxis=dict(side="bottom", tickfont=dict(size=12, color="#0f172a")),
        yaxis=dict(autorange="reversed", tickfont=dict(size=12, color="#0f172a")),
    )
    return fig


def _build_pca_figure(
    audit: dict,
    model_key: str,
    show_corpus_overlay: bool,
    vectors: np.ndarray,
    store: dict,
) -> go.Figure:
    evr = audit["pca_evr"]
    pts = audit["pca_points"]
    anchor = pts[0]

    fig = go.Figure()

    # Optional faint background projection of the 41-word lexical benchmark
    if show_corpus_overlay:
        corpus = [e for e in store["corpus"][model_key] if not e.get("is_extended_baseline")]
        c_vecs = np.vstack([np.asarray(e["vec_orig"], dtype=np.float64) for e in corpus])
        pca = PCA(n_components=2, random_state=42)
        pca.fit(vectors)
        c_coords = pca.transform(c_vecs)
        fig.add_trace(
            go.Scatter(
                x=c_coords[:, 0],
                y=c_coords[:, 1],
                mode="markers",
                name="41-Word Lexical Corpus",
                marker=dict(size=7, color="#94a3b8", opacity=0.45, line=dict(width=0.5, color="#ffffff")),
                text=[f"{e['word']} ({e['language']})" for e in corpus],
                customdata=[[e["macro_category"], e["distortion_score"]] for e in corpus],
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Category: %{customdata[0]}<br>"
                    "Corpus Drift: <b>%{customdata[1]:.3f}</b><extra></extra>"
                ),
            )
        )

    # Dashed drift lines connecting English source anchor to each Indic embedding
    for p in pts[1:]:
        fig.add_trace(
            go.Scatter(
                x=[anchor["x"], p["x"]],
                y=[anchor["y"], p["y"]],
                mode="lines",
                line=dict(color="rgba(185, 28, 28, 0.42)", width=1.6, dash="dash"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        mid_x = (anchor["x"] + p["x"]) / 2.0
        mid_y = (anchor["y"] + p["y"]) / 2.0
        fig.add_trace(
            go.Scatter(
                x=[mid_x],
                y=[mid_y],
                mode="text",
                text=[f"Δ {p['drift']:.2f}"],
                textfont=dict(family="JetBrains Mono, monospace", size=9.5, color="#991b1b"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Indic sentence points
    indic_pts = pts[1:]
    lang_palette = {
        "Kannada": "#0f766e",
        "Hindi": "#c2410c",
        "Tamil": "#7e22ce",
        "Marathi": "#b45309",
        "Telugu": "#0369a1",
    }
    colors = [lang_palette.get(p["language"], "#334155") for p in indic_pts]

    fig.add_trace(
        go.Scatter(
            x=[p["x"] for p in indic_pts],
            y=[p["y"] for p in indic_pts],
            mode="markers+text",
            name="Indic Embeddings",
            text=[p["language"] for p in indic_pts],
            textposition="top center",
            textfont=dict(size=12, color="#0f172a", family="Inter, sans-serif"),
            marker=dict(
                size=14,
                color=colors,
                line=dict(width=2, color="#ffffff"),
            ),
            customdata=[[p["script"], p["sim_to_anchor"], p["drift"], p["text"][:60]] for p in indic_pts],
            hovertemplate=(
                "<b>%{text}</b> (%{customdata[0]} script)<br>"
                "Cosine Sim vs. English: <b>%{customdata[1]:.4f}</b><br>"
                "Semantic Drift (1−cos): <b>%{customdata[2]:.4f}</b><br>"
                "<span style='color:#64748b'>%{customdata[3]}</span><extra></extra>"
            ),
        )
    )

    # English anchor point
    fig.add_trace(
        go.Scatter(
            x=[anchor["x"]],
            y=[anchor["y"]],
            mode="markers+text",
            name="English Source Anchor",
            text=[anchor["language"]],
            textposition="bottom center",
            textfont=dict(size=12.5, color="#1e3a8a", family="Inter, sans-serif"),
            marker=dict(
                symbol="diamond",
                size=17,
                color="#1e3a8a",
                line=dict(width=2, color="#ffffff"),
            ),
            customdata=[[anchor["text"][:70]]],
            hovertemplate=(
                "<b>%{text} (Source Anchor)</b><br>"
                "<span style='color:#64748b'>%{customdata[0]}</span><extra></extra>"
            ),
        )
    )

    fig.update_layout(
        height=470,
        margin=dict(l=60, r=30, t=28, b=55),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        font=dict(family="Inter, sans-serif", color="#0f172a"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(
            title=f"PC1 ({evr[0] * 100:.1f}% variance explained)",
            gridcolor="#e2e8f0",
            zerolinecolor="#cbd5e1",
        ),
        yaxis=dict(
            title=f"PC2 ({evr[1] * 100:.1f}% variance explained)",
            gridcolor="#e2e8f0",
            zerolinecolor="#cbd5e1",
        ),
    )
    return fig


def _build_category_bar_figure(cat_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    colors = {
        "English-Centric": "#1e3a8a",
        "Multilingual": "#0f766e",
    }
    for model_label in ["English-Centric", "Multilingual"]:
        sub = cat_df[cat_df["Model"] == model_label]
        fig.add_trace(
            go.Bar(
                name=model_label,
                x=sub["Category"],
                y=sub["Mean Drift"],
                error_y=dict(type="data", array=sub["Std Dev"], visible=True, color="#475569", thickness=1.2),
                marker_color=colors[model_label],
                text=[f"{v:.2f}" for v in sub["Mean Drift"]],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=11, color="#0f172a"),
                customdata=sub[["Model ID", "Sample Size (n)", "Min Drift", "Max Drift"]].values,
                hovertemplate=(
                    "<b>%{x}</b> · %{customdata[0]}<br>"
                    "Mean Drift (1−cos): <b>%{y:.4f}</b><br>"
                    "Range: %{customdata[2]:.3f} – %{customdata[3]:.3f} (n=%{customdata[1]})"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        height=400,
        margin=dict(l=55, r=25, t=35, b=55),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        font=dict(family="Inter, sans-serif", color="#0f172a"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        yaxis=dict(title="Mean Semantic Drift (1 − Cosine Sim.)", range=[0, 1.12], gridcolor="#e2e8f0"),
        xaxis=dict(title="Conceptual Category", gridcolor="#f8fafc"),
    )
    return fig


def _build_fertility_figure(breakdown_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        data=go.Bar(
            x=breakdown_df["Language"],
            y=breakdown_df["Subword Fertility"],
            marker_color=["#1e3a8a" if r == "Source Anchor" else "#b45309" for r in breakdown_df["Role"]],
            text=[f"{v:.2f}×" for v in breakdown_df["Subword Fertility"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color="#0f172a"),
            customdata=breakdown_df[["Script", "Est. Subwords"]].values,
            hovertemplate=(
                "<b>%{x}</b> (%{customdata[0]} script)<br>"
                "Est. subwords / word: <b>%{y:.2f}×</b><br>"
                "Est. total subwords: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=310,
        margin=dict(l=50, r=20, t=28, b=42),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        font=dict(family="Inter, sans-serif", color="#0f172a"),
        yaxis=dict(title="Est. Subwords / Word", range=[0, max(6.8, float(breakdown_df["Subword Fertility"].max()) * 1.2)], gridcolor="#e2e8f0"),
        xaxis=dict(title=""),
    )
    return fig


def main() -> None:
    try:
        store = load_benchmark_store()
    except Exception as exc:
        st.error(f"Unable to load benchmark embeddings dataset: {exc}")
        st.stop()

    encoder_status = get_live_encoder_status()
    presets = store["presets"]
    model_keys = list(store["models"].keys())
    model_labels = {k: store["models"][k]["label"] for k in model_keys}

    # ── Hero Header (Immediate first-paint, zero blank state) ────────────────
    status_badge_text = "Cached Benchmark Mode · Zero API Key Required"
    if encoder_status["has_hf_token"]:
        status_badge_text = "Cached Benchmark Mode · Live API Key Detected"

    st.markdown(
        f"""
<div class="hero-wrap">
  <div class="hero-top-row">
    <span class="eyebrow">Undergraduate AI / NLP Research Tool</span>
    <span class="mode-pill">● {html.escape(status_badge_text)}</span>
  </div>
  <h1 class="hero-title">Cross-Lingual Semantic Drift Auditor</h1>
  <p class="hero-subtitle">
    Quantifying how English-centric and multilingual sentence embedding models compress, distort,
    or preserve culturally rooted Indian idioms and philosophical concepts across <b>Kannada, Hindi,
    Tamil, Marathi, Telugu</b>, and a <b>41-word empirical corpus</b> using cosine similarity geometry.
  </p>
</div>
""",
        unsafe_allow_html=True,
    )

    # ── Hero Controls Bar ────────────────────────────────────────────────────
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.25, 1.85, 1.45])
    with ctrl_col1:
        audit_mode = st.radio(
            "Audit Mode",
            options=["Quick Demo Presets", "Live Custom Audit"],
            horizontal=True,
        )
    with ctrl_col2:
        preset_options = [p["id"] for p in presets]
        preset_lookup: Dict[str, dict] = {p["id"]: p for p in presets}
        selected_preset_id = st.selectbox(
            "Quick Demo Presets (5 Indian Idioms vs. English)",
            options=preset_options,
            format_func=lambda pid: preset_lookup[pid]["short_label"],
            index=0,
            disabled=(audit_mode != "Quick Demo Presets"),
            help="Select any precomputed cultural idiom benchmark for instant zero-latency analysis.",
        )
    with ctrl_col3:
        selected_model = st.selectbox(
            "Embedding Encoder Model",
            options=model_keys,
            format_func=lambda k: model_labels[k],
            index=0,
            help="Compare English-centric all-MiniLM-L6-v2 against multilingual MiniLM-L12-v2.",
        )

    active_preset = preset_lookup[selected_preset_id]
    runtime_caption = "Running in Cached Benchmark Mode — precomputed 64-D unit vectors (no API key or GPU required)."

    # ── Resolve Active Audit Inputs ──────────────────────────────────────────
    if audit_mode == "Quick Demo Presets":
        languages = list(active_preset["languages"])
        texts = [active_preset["sentences"][lang]["text"] for lang in languages]
        romanized = [active_preset["sentences"][lang]["romanized"] for lang in languages]
        glosses = [active_preset["sentences"][lang]["gloss"] for lang in languages]
        vectors = np.asarray(active_preset["embeddings"][selected_model], dtype=np.float64)
        audit_title = active_preset["title"]
        macro_category = active_preset["macro_category"]
        used_fallback = True
    else:
        default_langs = ["English", "Kannada", "Hindi", "Tamil", "Marathi", "Telugu"]
        if "custom_inputs" not in st.session_state:
            st.session_state["custom_inputs"] = {
                lang: active_preset["sentences"][lang]["text"] for lang in default_langs
            }

        languages = default_langs
        texts = [
            st.session_state["custom_inputs"].get(lang, active_preset["sentences"][lang]["text"])
            for lang in languages
        ]
        romanized = ["Custom input" if i > 0 else "English anchor" for i in range(len(languages))]
        glosses = ["User-entered parallel sentence" for _ in languages]
        vectors, used_fallback, runtime_caption = embed_custom_sentences(
            texts=texts,
            languages=languages,
            model_key=selected_model,
        )
        audit_title = "Live Custom Cross-Lingual Audit"
        macro_category = "Custom Input"

    st.caption(f"ℹ️ {runtime_caption}")

    # ── Compute Cached Metrics ───────────────────────────────────────────────
    audit = compute_audit_metrics(
        labels=tuple(languages),
        texts=tuple(texts),
        romanized=tuple(romanized),
        glosses=tuple(glosses),
        vectors_list=tuple(tuple(float(v) for v in row) for row in vectors),
        model_key=selected_model,
        preset_title=audit_title,
        macro_category=macro_category,
        anchor_index=0,
    )

    # ── 3-Card KPI Summary Row ───────────────────────────────────────────────
    _render_kpi_cards(audit)

    # ── 3 Clean Research Tabs ────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["Drift Auditor", "Vector Space Geometry", "Methodology & Export"])

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 1: DRIFT AUDITOR
    # ═════════════════════════════════════════════════════════════════════════
    with tab1:
        if audit_mode == "Quick Demo Presets":
            st.markdown(
                f"""
<div class="paper-card">
  <div class="paper-card-header">
    <span class="paper-phrase">{html.escape(active_preset["source_phrase"])}</span>
    <span class="cat-chip">{html.escape(active_preset["focus_language"])} · {html.escape(active_preset["macro_category"])}</span>
  </div>
  <div class="paper-gloss">
    <b>Transliteration:</b> <i>{html.escape(active_preset["romanized"])}</i> &nbsp;|&nbsp;
    <b>Literal gloss:</b> “{html.escape(active_preset["literal_gloss"])}”
  </div>
  <p class="paper-context">{html.escape(active_preset["cultural_context"])}</p>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="section-title">Live Custom Audit Input</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-caption">Edit any sentence below and click <b>Run Custom Audit</b>. '
                'If no HuggingFace API key is configured or the endpoint is rate-limited, the auditor falls back '
                'automatically to Cached Benchmark Mode with zero errors.</div>',
                unsafe_allow_html=True,
            )
            with st.form("live_custom_audit_form"):
                c_left, c_right = st.columns(2)
                updated_inputs: Dict[str, str] = {}
                for idx, lang in enumerate(languages):
                    target_col = c_left if idx % 2 == 0 else c_right
                    with target_col:
                        label_txt = f"{lang} (Source Anchor)" if idx == 0 else lang
                        updated_inputs[lang] = st.text_input(
                            label_txt,
                            value=st.session_state["custom_inputs"].get(lang, ""),
                            key=f"custom_input_{lang}",
                        )
                submitted = st.form_submit_button("Run Custom Audit", type="primary")
                if submitted:
                    cleaned = {
                        lang: (val.strip() if val.strip() else active_preset["sentences"][lang]["text"])
                        for lang, val in updated_inputs.items()
                    }
                    st.session_state["custom_inputs"] = cleaned
                    st.rerun()

        st.markdown('<div class="section-title">Cross-Lingual Cosine Similarity Matrix (N×N)</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-caption">Pairwise cosine similarity under <code>{html.escape(store["models"][selected_model]["id"])}</code>. '
            'Hover any cell to inspect both native sentences and Semantic Drift (1 − cos).</div>',
            unsafe_allow_html=True,
        )
        heatmap_fig = _build_heatmap_figure(audit, languages, texts)
        st.plotly_chart(heatmap_fig, **_full_width_kwargs(st.plotly_chart), config={"displayModeBar": False})

        st.markdown('<div class="section-title">Sentence-Level Drift Breakdown</div>', unsafe_allow_html=True)
        df_disp = audit["breakdown_df"][
            [
                "Language",
                "Role",
                "Text",
                "Script",
                "Cosine Similarity",
                "Semantic Drift (1 - cos)",
                "Subword Fertility",
                "Severity",
            ]
        ].copy()
        st.dataframe(
            df_disp,
            hide_index=True,
            column_config={
                "Cosine Similarity": st.column_config.NumberColumn(format="%.4f"),
                "Semantic Drift (1 - cos)": st.column_config.ProgressColumn(
                    "Semantic Drift (1 − cos)",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.4f",
                ),
                "Subword Fertility": st.column_config.NumberColumn(
                    "Subwords / Word",
                    format="%.2f×",
                    help="Estimated tokenizer fragmentation ratio for this Unicode script.",
                ),
            },
            **_full_width_kwargs(st.dataframe),
        )

        # Collapsible full 41-word lexical benchmark explorer
        with st.expander("Explore Full 41-Word Empirical Lexical Corpus (9 Indian Languages + Controls)"):
            corpus_df = get_corpus_dataframe(selected_model, include_extended=False)
            f1, f2 = st.columns(2)
            with f1:
                lang_opts = sorted(corpus_df["Language"].unique().tolist())
                sel_langs = st.multiselect("Filter Language", lang_opts, default=lang_opts)
            with f2:
                cat_opts = sorted(corpus_df["Macro Category"].unique().tolist())
                sel_cats = st.multiselect("Filter Macro Category", cat_opts, default=cat_opts)

            filtered_corpus = corpus_df[
                corpus_df["Language"].isin(sel_langs) & corpus_df["Macro Category"].isin(sel_cats)
            ]
            st.caption(f"Showing {len(filtered_corpus)} of {len(corpus_df)} empirically audited terms.")
            st.dataframe(
                filtered_corpus[
                    [
                        "Word / Concept",
                        "Language",
                        "Macro Category",
                        "English Translation",
                        "Orig ↔ EN",
                        "Orig ↔ Back",
                        "Semantic Drift",
                        "Severity",
                    ]
                ],
                hide_index=True,
                column_config={
                    "Orig ↔ EN": st.column_config.NumberColumn(format="%.4f"),
                    "Orig ↔ Back": st.column_config.NumberColumn(format="%.4f"),
                    "Semantic Drift": st.column_config.NumberColumn(format="%.4f"),
                },
                **_full_width_kwargs(st.dataframe),
            )

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 2: VECTOR SPACE GEOMETRY
    # ═════════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown('<div class="section-title">2D PCA Projection of Embedding Space</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Principal Component Analysis (<code>scikit-learn</code>) projecting 64-D '
            'unit-normalized vectors to 2D. Dashed red vectors connect the English source anchor directly to each '
            'Indic translation embedding, visualizing geometric semantic drift (Δ = 1 − cos).</div>',
            unsafe_allow_html=True,
        )
        overlay_corpus = st.checkbox(
            "Overlay 41-word lexical benchmark corpus in background",
            value=False,
        )
        pca_fig = _build_pca_figure(audit, selected_model, overlay_corpus, vectors, store)
        st.plotly_chart(pca_fig, **_full_width_kwargs(st.plotly_chart), config={"displayModeBar": False})

        total_evr = sum(audit["pca_evr"]) * 100.0
        st.markdown(
            f'<div class="callout-note"><b>Projection Fidelity:</b> The first two principal components preserve '
            f'<b>{total_evr:.1f}%</b> of total variance across the active {len(languages)}-sentence embedding subspace '
            f'(PC1: <b>{audit["pca_evr"][0] * 100:.1f}%</b>, PC2: <b>{audit["pca_evr"][1] * 100:.1f}%</b>). '
            f'Notice how Indo-Aryan Devanagari languages (Hindi, Marathi) and Dravidian languages (Kannada, Tamil, Telugu) '
            f'cluster closer to one another than to the English anchor under the monolingual encoder.</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-title">Category Drift Comparison Across Architectures</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Mean Semantic Drift (1 − cos) with ±1 SD error bars comparing '
            '<b>Literal Phrases</b> (control baselines), <b>Cultural Idioms</b>, and <b>Philosophical Terms</b> '
            'across both MiniLM encoders.</div>',
            unsafe_allow_html=True,
        )
        cat_df = get_category_drift_comparison()
        cat_fig = _build_category_bar_figure(cat_df)
        st.plotly_chart(cat_fig, **_full_width_kwargs(st.plotly_chart), config={"displayModeBar": False})

        en_philo = float(cat_df[(cat_df["Category"] == "Philosophical Terms") & (cat_df["Model"] == "English-Centric")]["Mean Drift"].iloc[0])
        ml_philo = float(cat_df[(cat_df["Category"] == "Philosophical Terms") & (cat_df["Model"] == "Multilingual")]["Mean Drift"].iloc[0])
        en_lit = float(cat_df[(cat_df["Category"] == "Literal Phrases") & (cat_df["Model"] == "English-Centric")]["Mean Drift"].iloc[0])
        reduction_pct = ((en_philo - ml_philo) / max(en_philo, 1e-6)) * 100.0

        st.markdown(
            f'<div class="callout-note"><b>Key Empirical Finding:</b> Under the English-centric encoder, '
            f'<i>Philosophical Terms</i> exhibit a mean drift of <b>{en_philo:.3f}</b> versus <b>{en_lit:.3f}</b> for '
            f'concrete <i>Literal Phrases</i>. Switching to <code>paraphrase-multilingual-MiniLM-L12-v2</code> '
            f'reduces philosophical term drift by <b>{reduction_pct:.1f}%</b> (down to <b>{ml_philo:.3f}</b>) — '
            f'confirming that semantic collapse is strongly shaped by encoder architecture and training corpora.</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-title">Estimated Tokenization Fertility by Script</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Approximate subword tokens generated per whitespace word under '
            f'<code>{html.escape(selected_model)}</code>. Higher fertility fragments semantic meaning before attention layers even run.</div>',
            unsafe_allow_html=True,
        )
        fert_fig = _build_fertility_figure(audit["breakdown_df"])
        st.plotly_chart(fert_fig, **_full_width_kwargs(st.plotly_chart), config={"displayModeBar": False})

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 3: METHODOLOGY & EXPORT
    # ═════════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown('<div class="section-title">Mathematical Formulation</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Formal definitions applied identically across all presets, '
            'custom audits, and benchmark corpus records.</div>',
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown("**1. Cosine Similarity**")
            st.latex(r"\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2}")
            st.caption("Measures angular alignment between L2-normalized text vectors in [-1, 1]; 1.0 indicates identical direction.")
        with m2:
            st.markdown("**2. Semantic Drift Score**")
            st.latex(r"D(\mathbf{u}, \mathbf{v}) = 1 - \cos(\mathbf{u}, \mathbf{v})")
            st.caption("Linear angular divergence metric. For the 41-word corpus, D = 1 − mean(cos(orig, EN), cos(orig, back-trans)).")
        with m3:
            st.markdown("**3. Centroid Variance**")
            st.latex(r"\sigma_c^2 = \frac{1}{N} \sum_{i=1}^{N} \|\mathbf{v}_i - \boldsymbol{\mu}\|_2^2, \quad \boldsymbol{\mu} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{v}_i")
            st.caption("Measures overall cross-lingual dispersion around the sentence set centroid; lower values imply tighter alignment.")

        st.markdown(
            f"""
<div class="metric-strip">
  <div class="metric-mini">
    <div class="metric-mini-label">Active Centroid Variance (σ²c)</div>
    <div class="metric-mini-val">{audit["centroid_variance"]:.4f}</div>
  </div>
  <div class="metric-mini">
    <div class="metric-mini-label">PCA 2D Explained Variance</div>
    <div class="metric-mini-val">{sum(audit["pca_evr"]) * 100:.1f}%</div>
  </div>
  <div class="metric-mini">
    <div class="metric-mini-label">Active Embedding Dimension</div>
    <div class="metric-mini-val">{vectors.shape[1]}-D unit</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-title">Severity Thresholds</div>', unsafe_allow_html=True)
        sev_table = pd.DataFrame([
            {"Drift Range (1 − cos)": "< 0.15", "Severity": "LOW", "Interpretation": "Cross-lingual meaning closely aligned; minimal cultural flattening."},
            {"Drift Range (1 − cos)": "0.15 – 0.30", "Severity": "MEDIUM", "Interpretation": "Moderate semantic shift; secondary nuances begin to attenuate."},
            {"Drift Range (1 − cos)": "0.30 – 0.50", "Severity": "HIGH", "Interpretation": "Substantial cultural information loss across vector space."},
            {"Drift Range (1 − cos)": "≥ 0.50", "Severity": "CRITICAL", "Interpretation": "Severe blind spot; English-centric representation dominates meaning."},
        ])
        st.dataframe(sev_table, hide_index=True, **_full_width_kwargs(st.dataframe))

        st.markdown('<div class="section-title">Tokenization Bias & Limitations</div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="callout-warn">
  <b>Methodological Transparency:</b><br>
  • <b>Subword Fertility Asymmetry:</b> English-centric WordPiece tokenizers (e.g., <code>all-MiniLM-L6-v2</code>) allocate 4×–6× more subword tokens per Indic word than for English, often fragmenting non-Latin scripts into unknown or character-level pieces. Measured drift therefore reflects <i>both</i> tokenizer fragmentation and semantic mismatch.<br>
  • <b>Polysemy & Gloss Reduction:</b> Culturally loaded words (e.g., <i>maya</i>, <i>rasa</i>, <i>paavam</i>) encode multiple simultaneous registers. Single-sentence English anchor glosses inevitably privilege one dominant meaning.<br>
  • <b>Embedding Anisotropy & Benchmark Scale:</b> Raw cosine similarities in MiniLM spaces occupy narrow upper-cone distributions (scores slightly above 1.0 in drift indicate negative cosine similarity from near-orthogonal/inverted representations). The empirical lexical corpus spans <i>n</i> = 41 words plus 6 extended literal controls; expanding to native-speaker human evaluations is the next research milestone.<br>
  • <b>Cached Benchmark Provenance:</b> To guarantee zero crashes, zero login walls, and sub-second load times without PyTorch on free hosting, precomputed 64-D unit vectors are factored via spectral decomposition from valid cosine similarity matrices (derived from our empirical MiniLM experiment dashboards for the 41-word corpus). Live custom inputs seamlessly fall back to an anchored TF-IDF character n-gram projector when no external API key is present.
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-title">Export Current Audit</div>', unsafe_allow_html=True)
        dl1, dl2, dl3 = st.columns(3)
        safe_slug = active_preset["id"] if audit_mode == "Quick Demo Presets" else "custom_audit"
        with dl1:
            st.download_button(
                label="Download Current Audit (CSV)",
                data=audit["csv_bytes"],
                file_name=f"semantic_drift_{safe_slug}_{selected_model}.csv",
                mime="text/csv",
                **_full_width_kwargs(st.download_button),
            )
        with dl2:
            st.download_button(
                label="Download Current Audit (JSON)",
                data=audit["json_bytes"],
                file_name=f"semantic_drift_{safe_slug}_{selected_model}.json",
                mime="application/json",
                **_full_width_kwargs(st.download_button),
            )
        with dl3:
            corpus_csv = get_corpus_dataframe(selected_model, include_extended=True).to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Download Full Corpus (CSV)",
                data=corpus_csv,
                file_name=f"cultural_blind_spots_corpus_{selected_model}.csv",
                mime="text/csv",
                **_full_width_kwargs(st.download_button),
            )

        with st.expander("BibTeX Citation"):
            st.code(
                """@misc{hadimani2026culturalblindspots,
  title  = {Cultural Blind Spots: Quantifying Cross-Lingual Semantic Drift in Indian Language AI Embeddings},
  author = {Hadimani, Somesh},
  year   = {2026},
  url    = {https://github.com/hawkinggradia-commits/cultural-blind-spots},
  note   = {Interactive research auditor built with Streamlit, Plotly, and scikit-learn}
}""",
                language="bibtex",
            )

    st.markdown(
        """
<div class="footer-note">
  Cross-Lingual Semantic Drift Auditor · Somesh Hadimani ·
  <a href="https://github.com/hawkinggradia-commits/cultural-blind-spots" target="_blank" style="color:#1e3a8a;text-decoration:none;">GitHub Repository</a> ·
  <a href="https://cultural-blind09-spots.streamlit.app" target="_blank" style="color:#1e3a8a;text-decoration:none;">Live Demo</a>
</div>
""",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
