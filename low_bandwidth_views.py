"""
low_bandwidth_views.py
Ultra-lightweight HTML tables & compact inline SVG summaries (<2 KB each)
used when Low-Bandwidth / Rural Connection Mode is enabled so students on slow
village mobile data can read the complete research without downloading heavy
interactive Plotly WebGL/JS bundles.
"""

from __future__ import annotations

import html
import math
from typing import List

import numpy as np
import pandas as pd


def _esc(val: object) -> str:
    return html.escape(str(val))


def _bar_svg(value: float, max_val: float, color: str, width: int = 96, height: int = 10) -> str:
    pct = max(0.0, min(1.0, float(value) / max(max_val, 1e-6)))
    fill_w = round(pct * width, 1)
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'style="vertical-align:middle;margin-right:6px;">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="3" fill="#E7E5E4"/>'
        f'<rect x="0" y="0" width="{fill_w}" height="{height}" rx="3" fill="{color}"/>'
        f'</svg>'
    )


def lite_telephone_html(hops_un: List[dict], hops_an: List[dict], anchored: bool) -> str:
    active = hops_an if anchored else hops_un
    color = "#0F766E" if anchored else "#C2410C"
    rows = []
    for h in active:
        rows.append(
            f"<tr>"
            f"<td><b>H{h['hop']}</b></td>"
            f"<td>{_esc(h['text'])}</td>"
            f"<td>{_bar_svg(h['cosine_retention'], 1.0, color)}{h['cosine_retention']:.3f}</td>"
            f"<td>{h['drift']:.3f}</td>"
            f"<td>{h['semantic_entropy_bits']:.2f}b</td>"
            f"</tr>"
        )
    mode_lbl = "Anchored Repair Path" if anchored else "Unanchored Decay Path"
    return (
        f'<div class="lite-wrap"><div class="lite-cap">Compact View · {_esc(mode_lbl)} (Hops 0→5)</div>'
        f'<table class="lite-table"><thead><tr>'
        f'<th>Hop</th><th>Translated State</th><th>Retention (cos)</th><th>Drift</th><th>Entropy</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def lite_retention_html(hops_un: List[dict], hops_an: List[dict]) -> str:
    rows = []
    for hu, ha in zip(hops_un, hops_an):
        gain = (ha["cosine_retention"] - hu["cosine_retention"]) * 100.0
        rows.append(
            f"<tr>"
            f"<td><b>H{hu['hop']}</b></td>"
            f"<td style='color:#9A3412;'>{hu['cosine_retention']:.3f}</td>"
            f"<td style='color:#0F766E;font-weight:600;'>{ha['cosine_retention']:.3f}</td>"
            f"<td>{gain:+.1f}%</td>"
            f"</tr>"
        )
    return (
        f'<div class="lite-wrap"><table class="lite-table"><thead><tr>'
        f'<th>Hop</th><th>Unanchored</th><th>Anchored</th><th>Δ Retention</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def lite_triangle_svg(concept: dict, m_data: dict) -> str:
    s_oe = float(m_data["sim_orig_en"])
    s_ob = float(m_data["sim_orig_back"])
    s_eb = float(m_data["sim_en_back"])
    return (
        '<div class="lite-wrap" style="text-align:center;">'
        '<svg width="290" height="165" viewBox="0 0 290 165" role="img" aria-label="Semantic Triangle">'
        '<polygon points="48,128 242,128 145,28" fill="#FFF7ED" stroke="#44403C" stroke-width="1.8"/>'
        '<circle cx="48" cy="128" r="7" fill="#0F766E"/>'
        '<circle cx="242" cy="128" r="7" fill="#C2410C"/>'
        '<circle cx="145" cy="28" r="7" fill="#B45309"/>'
        f'<text x="48" y="148" text-anchor="middle" font-size="10.5" fill="#18181B">{_esc(concept["romanized"])}</text>'
        '<text x="242" y="148" text-anchor="middle" font-size="10.5" fill="#18181B">EN Pivot</text>'
        '<text x="145" y="16" text-anchor="middle" font-size="10.5" fill="#18181B">Back-Trans.</text>'
        f'<text x="145" y="144" text-anchor="middle" font-size="10" font-family="monospace" fill="#9A3412">cos={s_oe:.3f}</text>'
        f'<text x="72" y="74" text-anchor="middle" font-size="9.5" font-family="monospace" fill="#B45309">{s_ob:.3f}</text>'
        f'<text x="218" y="74" text-anchor="middle" font-size="9.5" font-family="monospace" fill="#0F766E">{s_eb:.3f}</text>'
        '</svg></div>'
    )


def lite_radar_html(concept: dict, models_meta: dict) -> str:
    axes = list(next(iter(concept["models"].values()))["radar"].keys())
    m_keys = list(models_meta.keys())
    header_cols = "".join(
        f"<th>{_esc(models_meta[k]['short_label'])} ({_esc(concept['models'][k]['grade'])})</th>"
        for k in m_keys
    )
    rows = []
    for ax in axes:
        cells = "".join(
            f"<td>{_bar_svg(concept['models'][k]['radar'][ax], 100.0, models_meta[k]['color'], 58, 8)}"
            f"{concept['models'][k]['radar'][ax]:.1f}</td>"
            for k in m_keys
        )
        rows.append(f"<tr><td><b>{_esc(ax)}</b></td>{cells}</tr>")
    return (
        f'<div class="lite-wrap"><table class="lite-table"><thead><tr>'
        f'<th>Fidelity Axis</th>{header_cols}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def lite_bridge_html(bridges: List[dict], active_bridge: dict, view_mode: str) -> str:
    if view_mode == "Focused Radial Empathy Network":
        rows = [
            f"<tr style='background:#FFF7ED;'><td><b>English (Flattened)</b></td>"
            f"<td>“{_esc(active_bridge['english_flattened_gloss'])}”</td>"
            f"<td>—</td><td style='color:#9A3412;font-weight:700;'>Drift {active_bridge['english_drift']:.3f}</td></tr>"
        ]
        for s in active_bridge["soul_siblings"]:
            rows.append(
                f"<tr><td><b>{_esc(s['culture'])}</b> ({_esc(s['region'])})</td>"
                f"<td>{_esc(s['native'])} · <i>{_esc(s['term'])}</i></td>"
                f"<td>{_bar_svg(s['resonance'], 1.0, '#0F766E', 66, 8)}{int(round(s['resonance'] * 100))}%</td>"
                f"<td>{_esc(s['nuance'])}</td></tr>"
            )
        return (
            f'<div class="lite-wrap"><div class="lite-cap">Compact Empathy Table · '
            f'{_esc(active_bridge["romanized"])} ({_esc(active_bridge["native_script"])})</div>'
            f'<table class="lite-table"><thead><tr>'
            f'<th>Culture / Margin</th><th>Term</th><th>Resonance</th><th>Nuance / Drift</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )

    rows = []
    for b in bridges:
        sibs = " · ".join(f"{s['term']} ({s['culture']})" for s in b["soul_siblings"])
        rows.append(
            f"<tr><td><b>{_esc(b['indian_language'])}</b></td>"
            f"<td>{_esc(b['romanized'])} ({_esc(b['native_script'])})</td>"
            f"<td style='color:#9A3412;'>“{_esc(b['english_flattened_gloss'])}” ({b['english_drift']:.2f})</td>"
            f"<td style='color:#0F766E;'>{_esc(sibs)}</td></tr>"
        )
    return (
        f'<div class="lite-wrap"><div class="lite-cap">Global Constellation (All 9 Bridges · Text Summary)</div>'
        f'<table class="lite-table"><thead><tr>'
        f'<th>Language</th><th>Indian Concept</th><th>English Flattening</th><th>Global Soul-Siblings</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def lite_harm_html(domain_cases: List[dict], domain_name: str) -> str:
    rows = []
    for c in domain_cases:
        cut = ((c["naive_drift"] - c["safe_drift"]) / max(c["naive_drift"], 1e-6)) * 100.0
        rows.append(
            f"<tr><td><b>{_esc(c['language'])}</b></td>"
            f"<td>{_esc(c['title'])}</td>"
            f"<td>{_bar_svg(c['naive_drift'], 1.0, '#C2410C', 60, 8)}{c['naive_drift']:.3f}</td>"
            f"<td>{_bar_svg(c['safe_drift'], 1.0, '#0F766E', 60, 8)}{c['safe_drift']:.3f}</td>"
            f"<td style='color:#0F766E;font-weight:700;'>−{cut:.0f}%</td></tr>"
        )
    return (
        f'<div class="lite-wrap"><div class="lite-cap">{_esc(domain_name)} · Drift Reduction Summary</div>'
        f'<table class="lite-table"><thead><tr>'
        f'<th>Language</th><th>Case</th><th>Naive AI</th><th>Safe Prompt</th><th>Risk Cut</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def lite_pca_html(atlas_pca: dict) -> str:
    df = atlas_pca["df"]
    evr = atlas_pca["evr"]
    pts = df[~df["is_anchor"]].sort_values("drift", ascending=False).head(18)
    rows = []
    for _, r in pts.iterrows():
        rows.append(
            f"<tr><td><b>{_esc(r['language'])}</b></td>"
            f"<td>{_esc(r['native'])}</td>"
            f"<td>{_esc(r['category'])}</td>"
            f"<td>{r['x']:+.2f}</td><td>{r['y']:+.2f}</td>"
            f"<td>{r['drift']:.3f}</td><td>{r['angular_deg']:.1f}°</td></tr>"
        )
    return (
        f'<div class="lite-wrap"><div class="lite-cap">Compact PCA Projection Table · '
        f'PC1 {evr[0]*100:.1f}% · PC2 {evr[1]*100:.1f}% (top 18 by drift)</div>'
        f'<table class="lite-table"><thead><tr>'
        f'<th>Language</th><th>Term</th><th>Category</th><th>PC1</th><th>PC2</th><th>Drift</th><th>θ°</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def lite_category_drift_html(cat_df: pd.DataFrame) -> str:
    rows = []
    for _, r in cat_df.iterrows():
        rows.append(
            f"<tr>"
            f"<td><b>{_esc(r['Category'])}</b><br><span style='color:#57534E;font-size:0.74rem;'>n={int(r['Count'])}</span></td>"
            f"<td>{_bar_svg(r['all-MiniLM-L6-v2'], 1.0, '#C2410C', 46, 8)}{r['all-MiniLM-L6-v2']:.3f}</td>"
            f"<td>{_bar_svg(r['Multilingual MiniLM-L12'], 1.0, '#B45309', 46, 8)}{r['Multilingual MiniLM-L12']:.3f}</td>"
            f"<td>{_bar_svg(r['IndicBERTv2 / LaBSE'], 1.0, '#1E3A8A', 46, 8)}{r['IndicBERTv2 / LaBSE']:.3f}</td>"
            f"<td>{_bar_svg(r['Anchored Drift (MiniLM-L6)'], 1.0, '#0F766E', 46, 8)}{r['Anchored Drift (MiniLM-L6)']:.3f}</td>"
            f"</tr>"
        )
    return (
        f'<div class="lite-wrap"><div class="lite-cap">Category-Level Mean Drift &amp; Cultural Anchor Repair ({len(cat_df)} Categories)</div>'
        f'<table class="lite-table"><thead><tr>'
        f'<th>Category</th><th>MiniLM-L6</th><th>MiniLM-L12</th><th>IndicBERTv2</th><th>Anchored (L6)</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def lite_heatmap_html(heat_df: pd.DataFrame) -> str:
    def _cell_bg(val: float) -> str:
        if np.isnan(val):
            return "#FAF9F6"
        if val < 0.30:
            return "#CCFBF1"
        if val < 0.55:
            return "#FEF3C7"
        if val < 0.78:
            return "#FFEDD5"
        return "#FEE2E2"

    hdr = "".join(f"<th>{_esc(c)}</th>" for c in heat_df.columns)
    rows = []
    for lang, row in heat_df.iterrows():
        tds = "".join(
            f'<td style="background:{_cell_bg(v)};text-align:center;font-family:monospace;font-weight:600;">'
            f'{f"{v:.2f}" if not np.isnan(v) else "—"}</td>'
            for v in row.values
        )
        rows.append(f"<tr><td><b>{_esc(lang)}</b></td>{tds}</tr>")
    return (
        f'<div class="lite-wrap"><div class="lite-cap">9-Language × {len(heat_df.columns)}-Category Mean Drift Matrix</div>'
        f'<table class="lite-table"><thead><tr><th>Language</th>{hdr}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def lite_proverb_drift_html(proverbs: List[dict]) -> str:
    rows = []
    for p in proverbs:
        twins = " · ".join(f"{eq['culture']}" for eq in p["equivalents"])
        rows.append(
            f"<tr>"
            f"<td><b>{_esc(p['language'])}</b></td>"
            f"<td>{_esc(p['native'])}<br><span style='color:#57534E;font-size:0.74rem;'>{_esc(p['theme'])}</span></td>"
            f"<td>{_bar_svg(p['literal_drift'], 1.0, '#C2410C', 52, 8)}{p['literal_drift']:.2f}</td>"
            f"<td>{_bar_svg(p['intent_drift'], 1.0, '#0F766E', 52, 8)}{p['intent_drift']:.2f}</td>"
            f"<td style='color:#0F766E;font-size:0.77rem;'>{_esc(twins)}</td>"
            f"</tr>"
        )
    return (
        f'<div class="lite-wrap"><div class="lite-cap">Proverb Metaphor Drift — Literal AI vs. Cultural-Intent Matching</div>'
        f'<table class="lite-table"><thead><tr>'
        f'<th>Language</th><th>Proverb</th><th>Literal AI Drift</th><th>Intent Drift</th><th>Continental Twins</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def lite_kinship_drift_html(
    items: List[dict],
    show_anchored: bool = True,
    western_model: str = "all-MiniLM-L6-v2",
) -> str:
    use_multi = western_model == "paraphrase-multilingual-MiniLM-L12-v2"
    rows = []
    for k in items:
        west_d = float(k.get("multilingual_drift", k["unanchored_drift"])) if use_multi else float(k["unanchored_drift"])
        anc_d = float(k["anchored_drift"])
        cut = ((west_d - anc_d) / max(west_d, 1e-6)) * 100.0
        anc_cell = (
            f"<td>{_bar_svg(anc_d, 1.0, '#0F766E', 46, 8)}{anc_d:.3f}</td>"
            f"<td style='color:#0F766E;font-weight:700;'>−{cut:.0f}%</td>"
            if show_anchored
            else "<td style='color:#57534E;'>Toggle ON</td><td style='color:#57534E;'>—</td>"
        )
        rows.append(
            f"<tr>"
            f"<td><b>{_esc(k['term'])}</b><br><span style='color:#57534E;font-size:0.74rem;'>{_esc(k['native_scripts'])}</span></td>"
            f"<td style='color:#9A3412;font-weight:600;'>“{_esc(k['collapsed_english'])}”</td>"
            f"<td>{_bar_svg(west_d, 1.0, '#C2410C', 46, 8)}{west_d:.3f}</td>"
            f"<td style='color:#9A3412;'>{k['warmth_loss_pct']}%</td>"
            f"<td style='color:#B45309;'>{k['hierarchy_loss_pct']}%</td>"
            f"{anc_cell}"
            f"</tr>"
        )
    return (
        f'<div class="lite-wrap"><div class="lite-cap">Kinship &amp; Respect Drift — Collapsed English vs. Cultural Anchor ({_esc(western_model)})</div>'
        f'<table class="lite-table"><thead><tr>'
        f'<th>Kinship Term</th><th>Collapsed EN</th><th>Western Drift</th><th>Warmth Lost</th><th>Hierarchy Lost</th><th>Anchored Drift</th><th>Restored</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def lite_geometry_intuition_svg(
    s_val: float,
    theta_deg: float,
    tri_drift: float,
    landmarks: List[dict],
) -> str:
    """Compact <2 KB inline SVG unit-circle visualizer for Rural Low-Bandwidth Mode."""
    s = max(-1.0, min(1.0, float(s_val)))
    vx = s
    vy = math.sqrt(max(0.0, 1.0 - s * s))
    tb = math.radians(theta_deg * 0.86)
    bx, by = math.cos(tb), math.sin(tb)

    cx, cy, rad = 170.0, 158.0, 122.0
    px_orig, py_orig = cx + rad, cy
    px_en, py_en = cx + rad * vx, cy - rad * vy
    px_back, py_back = cx + rad * bx, cy - rad * by

    if s >= 0.70:
        col = "#0F766E"
    elif s >= 0.35:
        col = "#B45309"
    elif s >= 0.0:
        col = "#C2410C"
    else:
        col = "#991B1B"

    dots = []
    for lm in landmarks:
        lx = cx + rad * float(lm["x"])
        ly = cy - rad * float(lm["y"])
        dots.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.6" fill="{lm["color"]}" stroke="#FFFFFF" stroke-width="0.9"/>')

    return (
        '<div class="lite-wrap" style="text-align:center;">'
        '<div class="lite-cap">Compact Unit Circle · Cosine Similarity &amp; Distortion Triangle</div>'
        '<svg width="340" height="195" viewBox="0 0 340 195" role="img" aria-label="Unit Circle Geometry">'
        f'<path d="M {cx-rad:.1f},{cy:.1f} A {rad:.1f},{rad:.1f} 0 0,1 {cx+rad:.1f},{cy:.1f}" fill="none" stroke="#D6D3D1" stroke-width="2"/>'
        f'<line x1="{cx-rad-10:.1f}" y1="{cy:.1f}" x2="{cx+rad+10:.1f}" y2="{cy:.1f}" stroke="#57534E" stroke-width="1.2"/>'
        f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{cy-rad-10:.1f}" stroke="#E7E5E4" stroke-width="1" stroke-dasharray="3,3"/>'
        f'<polygon points="{px_orig:.1f},{py_orig:.1f} {px_en:.1f},{py_en:.1f} {px_back:.1f},{py_back:.1f}" fill="rgba(194,65,12,0.12)" stroke="#57534E" stroke-width="1" stroke-dasharray="3,2"/>'
        f'<line x1="{px_en:.1f}" y1="{py_en:.1f}" x2="{px_en:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="1.2" stroke-dasharray="3,3"/>'
        f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{px_orig:.1f}" y2="{py_orig:.1f}" stroke="#0F766E" stroke-width="2.6"/>'
        f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{px_en:.1f}" y2="{py_en:.1f}" stroke="{col}" stroke-width="2.8"/>'
        f'{"".join(dots)}'
        f'<circle cx="{px_orig:.1f}" cy="{py_orig:.1f}" r="5" fill="#0F766E" stroke="#FFFFFF" stroke-width="1.2"/>'
        f'<circle cx="{px_en:.1f}" cy="{py_en:.1f}" r="5.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>'
        f'<text x="{cx:.1f}" y="22" text-anchor="middle" font-size="10" font-family="monospace" fill="#44403C">s={s:+.2f} · θ={theta_deg:.1f}° · D△={tri_drift:.3f}</text>'
        f'<text x="{cx-rad:.1f}" y="{cy+16:.1f}" text-anchor="middle" font-size="9.5" font-family="monospace" fill="#57534E">−1.0</text>'
        f'<text x="{cx:.1f}" y="{cy+16:.1f}" text-anchor="middle" font-size="9.5" font-family="monospace" fill="#57534E">0</text>'
        f'<text x="{cx+rad:.1f}" y="{cy+16:.1f}" text-anchor="middle" font-size="9.5" font-family="monospace" fill="#0F766E">+1.0 (v_orig)</text>'
        '</svg></div>'
    )


def lite_distribution_stats_html(stats_df: pd.DataFrame, group_col: str, caption: str) -> str:
    """Compact low-bandwidth range/median SVG + statistical summary table."""
    rows = []
    for _, r in stats_df.iterrows():
        lo_x = max(0.0, min(88.0, float(r["Min"]) * 88.0))
        hi_x = max(lo_x + 2.0, min(88.0, float(r["Max"]) * 88.0))
        med_x = max(0.0, min(88.0, float(r["Median"]) * 88.0))
        svg = (
            '<svg width="88" height="12" viewBox="0 0 88 12" style="vertical-align:middle;margin-right:6px;">'
            '<rect x="0" y="5" width="88" height="2" rx="1" fill="#E7E5E4"/>'
            f'<line x1="{lo_x:.1f}" y1="6" x2="{hi_x:.1f}" y2="6" stroke="#C2410C" stroke-width="4" stroke-linecap="round"/>'
            f'<circle cx="{med_x:.1f}" cy="6" r="3.5" fill="#18181B" stroke="#FFFFFF" stroke-width="0.9"/>'
            '</svg>'
        )
        rows.append(
            f"<tr>"
            f"<td><b>{_esc(r[group_col])}</b> (n={int(r['N'])})</td>"
            f"<td>{svg}{r['Mean']:.3f} ± {r['Std Dev']:.3f}</td>"
            f"<td>{r['Median']:.3f} ({r['IQR (Q3−Q1)']:.3f})</td>"
            f"<td>{r['Min']:.3f}–{r['Max']:.3f}</td>"
            f"<td>{_esc(r['Worst-Case Outlier'])}</td>"
            f"<td style='color:#0F766E;font-weight:700;'>−{r['Anchor Repair (%)']:.1f}%</td>"
            f"</tr>"
        )
    return (
        f'<div class="lite-wrap"><div class="lite-cap">{_esc(caption)}</div>'
        f'<table class="lite-table"><thead><tr>'
        f'<th>{_esc(group_col)}</th><th>Mean ± SD (Range)</th><th>Median (IQR)</th><th>Min–Max</th><th>Worst Outlier</th><th>Anchor Cut</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )
