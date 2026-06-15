"""
dashboard_gen.py
Generates a stunning, self-contained interactive HTML dashboard.
All charts use Chart.js (CDN). No build step required — open the output HTML directly.
"""

from __future__ import annotations
import json
import html as html_module
from datetime import datetime


def _escape(text: str) -> str:
    return html_module.escape(str(text), quote=True)


def generate_dashboard(
    results: list,
    summary: dict,
    output_path: str = "cultural_blind_spots_dashboard.html",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
):
    """Render the full interactive HTML dashboard and write it to output_path."""

    # ── Serialise data for JS ────────────────────────────────────────────────
    words_json  = json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2)
    summary_json = json.dumps(summary, ensure_ascii=False, indent=2)

    lang_labels  = list(summary["by_language"].keys())
    lang_scores  = list(summary["by_language"].values())
    cat_labels   = list(summary["by_category"].keys())
    cat_scores   = list(summary["by_category"].values())

    severity_colors_map = {
        "LOW":      "rgba(34,197,94,0.85)",
        "MEDIUM":   "rgba(234,179,8,0.85)",
        "HIGH":     "rgba(249,115,22,0.85)",
        "CRITICAL": "rgba(239,68,68,0.85)",
    }
    scatter_datasets = {"LOW": [], "MEDIUM": [], "HIGH": [], "CRITICAL": []}
    for r in results:
        d = r.to_dict()
        scatter_datasets[d["severity"]].append({
            "x": d["sim_orig_en"],
            "y": d["sim_orig_back"],
            "label": d["word"],
            "distortion": d["distortion_score"],
        })

    scatter_ds_json = json.dumps([
        {
            "label": sev,
            "data": pts,
            "backgroundColor": severity_colors_map[sev],
            "pointRadius": 8,
            "pointHoverRadius": 12,
        }
        for sev, pts in scatter_datasets.items()
        if pts
    ], ensure_ascii=False)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n_words = summary["total_words"]
    avg_dist = summary["avg_distortion"]
    max_dist = summary["max_distortion"]
    n_critical = summary["severity_counts"].get("CRITICAL", 0)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Cultural Blind Spots — Indian Language Embedding Analysis</title>
  <meta name="description"
        content="Interactive dashboard exposing where AI embedding models suffer cultural blind spots when processing Indian languages."/>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet"/>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    /* ── Reset & tokens ───────────────────────────────────────────────────── */
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    :root {{
      --bg:          #050a18;
      --bg2:         #0a1428;
      --surface:     rgba(255,255,255,0.04);
      --surface2:    rgba(255,255,255,0.08);
      --border:      rgba(255,255,255,0.10);
      --accent:      #6366f1;
      --accent2:     #8b5cf6;
      --gold:        #f59e0b;
      --text:        #e2e8f0;
      --text-muted:  #64748b;
      --low:         #22c55e;
      --medium:      #eab308;
      --high:        #f97316;
      --critical:    #ef4444;
      --radius:      16px;
      --radius-sm:   10px;
      --glow:        0 0 40px rgba(99,102,241,0.15);
      --transition:  0.25s cubic-bezier(0.4,0,0.2,1);
    }}
    html {{ scroll-behavior: smooth; }}
    body {{
      font-family: 'Inter', sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      overflow-x: hidden;
    }}

    /* ── Animated background ──────────────────────────────────────────────── */
    body::before {{
      content: '';
      position: fixed;
      inset: 0;
      background:
        radial-gradient(ellipse 80% 60% at 20% 10%, rgba(99,102,241,0.12) 0%, transparent 60%),
        radial-gradient(ellipse 60% 50% at 80% 80%, rgba(139,92,246,0.10) 0%, transparent 60%),
        radial-gradient(ellipse 50% 40% at 60% 30%, rgba(245,158,11,0.05) 0%, transparent 50%);
      pointer-events: none;
      z-index: 0;
    }}

    /* ── Layout ───────────────────────────────────────────────────────────── */
    .page {{ position: relative; z-index: 1; }}
    .container {{ max-width: 1400px; margin: 0 auto; padding: 0 24px; }}

    /* ── Nav ──────────────────────────────────────────────────────────────── */
    nav {{
      position: sticky; top: 0; z-index: 100;
      background: rgba(5,10,24,0.85);
      backdrop-filter: blur(20px);
      border-bottom: 1px solid var(--border);
      padding: 16px 24px;
      display: flex; align-items: center; gap: 16px;
    }}
    .nav-logo {{
      font-size: 1.1rem; font-weight: 800; letter-spacing: -0.02em;
      background: linear-gradient(135deg, var(--accent), var(--gold));
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }}
    .nav-badge {{
      font-size: 0.7rem; font-weight: 600; padding: 3px 10px;
      background: rgba(99,102,241,0.15); border: 1px solid rgba(99,102,241,0.3);
      color: #a5b4fc; border-radius: 100px; letter-spacing: 0.05em;
    }}
    .nav-meta {{ margin-left: auto; font-size: 0.75rem; color: var(--text-muted); }}

    /* ── Hero ─────────────────────────────────────────────────────────────── */
    .hero {{ padding: 80px 0 60px; text-align: center; }}
    .hero-eyebrow {{
      display: inline-flex; align-items: center; gap: 8px;
      font-size: 0.8rem; font-weight: 600; letter-spacing: 0.12em;
      color: #a5b4fc; text-transform: uppercase; margin-bottom: 24px;
      padding: 6px 18px; background: rgba(99,102,241,0.1);
      border: 1px solid rgba(99,102,241,0.25); border-radius: 100px;
    }}
    .hero h1 {{
      font-size: clamp(2.2rem, 5vw, 4rem);
      font-weight: 900; line-height: 1.1;
      letter-spacing: -0.04em; margin-bottom: 20px;
    }}
    .hero h1 span {{
      background: linear-gradient(135deg, #818cf8, #c084fc, var(--gold));
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }}
    .hero-sub {{
      font-size: 1.1rem; color: var(--text-muted); max-width: 680px; margin: 0 auto 48px;
      line-height: 1.7;
    }}

    /* ── Stat cards ───────────────────────────────────────────────────────── */
    .stats-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 16px; margin-bottom: 64px;
    }}
    .stat-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 24px 20px;
      text-align: center;
      transition: var(--transition);
      position: relative; overflow: hidden;
    }}
    .stat-card::before {{
      content: ''; position: absolute;
      inset: 0; background: var(--glow); opacity: 0;
      transition: var(--transition);
    }}
    .stat-card:hover {{ border-color: rgba(99,102,241,0.4); transform: translateY(-2px); }}
    .stat-card:hover::before {{ opacity: 1; }}
    .stat-value {{
      font-size: 2.4rem; font-weight: 800; letter-spacing: -0.04em;
      background: linear-gradient(135deg, #fff, #a5b4fc);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      margin-bottom: 6px;
    }}
    .stat-label {{ font-size: 0.78rem; color: var(--text-muted); font-weight: 500; text-transform: uppercase; letter-spacing: 0.06em; }}

    /* ── Section headers ──────────────────────────────────────────────────── */
    .section {{ margin-bottom: 80px; }}
    .section-header {{ margin-bottom: 32px; }}
    .section-title {{
      font-size: 1.6rem; font-weight: 800; letter-spacing: -0.03em; margin-bottom: 8px;
    }}
    .section-desc {{ font-size: 0.9rem; color: var(--text-muted); line-height: 1.6; }}
    .section-tag {{
      display: inline-block; font-size: 0.68rem; font-weight: 700;
      letter-spacing: 0.1em; text-transform: uppercase;
      color: var(--gold); background: rgba(245,158,11,0.1);
      border: 1px solid rgba(245,158,11,0.25);
      padding: 3px 12px; border-radius: 100px; margin-bottom: 12px;
    }}

    /* ── Chart grid ───────────────────────────────────────────────────────── */
    .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
    @media (max-width: 900px) {{ .chart-grid {{ grid-template-columns: 1fr; }} }}

    .chart-card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 28px;
      transition: var(--transition);
    }}
    .chart-card:hover {{ border-color: rgba(99,102,241,0.3); }}
    .chart-card.full {{ grid-column: 1 / -1; }}
    .chart-title {{ font-size: 1rem; font-weight: 700; margin-bottom: 4px; }}
    .chart-subtitle {{ font-size: 0.78rem; color: var(--text-muted); margin-bottom: 20px; }}
    .chart-wrap {{ position: relative; height: 320px; }}
    .chart-wrap.tall {{ height: 420px; }}

    /* ── Severity legend ──────────────────────────────────────────────────── */
    .severity-legend {{
      display: flex; gap: 20px; flex-wrap: wrap; margin-bottom: 12px;
    }}
    .sev-item {{ display: flex; align-items: center; gap: 8px; font-size: 0.8rem; }}
    .sev-dot {{
      width: 10px; height: 10px; border-radius: 50%;
      flex-shrink: 0;
    }}

    /* ── Filter bar ───────────────────────────────────────────────────────── */
    .filter-bar {{
      display: flex; gap: 12px; flex-wrap: wrap;
      align-items: center; margin-bottom: 28px;
    }}
    .filter-btn {{
      padding: 8px 18px; border-radius: 100px; border: 1px solid var(--border);
      background: var(--surface); color: var(--text);
      font-size: 0.8rem; font-weight: 500; cursor: pointer;
      transition: var(--transition); font-family: inherit;
    }}
    .filter-btn:hover, .filter-btn.active {{
      border-color: var(--accent); background: rgba(99,102,241,0.15);
      color: #a5b4fc;
    }}
    .search-box {{
      padding: 8px 16px; border-radius: 100px; border: 1px solid var(--border);
      background: var(--surface); color: var(--text);
      font-size: 0.85rem; font-family: inherit;
      outline: none; width: 240px; transition: var(--transition);
    }}
    .search-box::placeholder {{ color: var(--text-muted); }}
    .search-box:focus {{ border-color: var(--accent); box-shadow: 0 0 0 3px rgba(99,102,241,0.1); }}
    .filter-count {{
      margin-left: auto; font-size: 0.78rem; color: var(--text-muted);
    }}

    /* ── Word cards grid ──────────────────────────────────────────────────── */
    .words-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
      gap: 16px;
    }}
    .word-card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 22px;
      cursor: pointer; transition: var(--transition);
      position: relative; overflow: hidden;
    }}
    .word-card::after {{
      content: ''; position: absolute;
      left: 0; top: 0; bottom: 0; width: 3px;
      background: var(--sev-color);
      border-radius: 3px 0 0 3px;
    }}
    .word-card:hover {{
      border-color: var(--sev-color); transform: translateY(-3px);
      box-shadow: 0 12px 40px rgba(0,0,0,0.4);
    }}
    .word-card.hidden {{ display: none; }}

    .card-header {{ display: flex; align-items: flex-start; justify-content: space-between; margin-bottom: 12px; }}
    .card-word {{ font-size: 1.05rem; font-weight: 700; line-height: 1.3; }}
    .card-lang {{
      font-size: 0.68rem; font-weight: 600; letter-spacing: 0.06em;
      text-transform: uppercase; padding: 3px 10px; border-radius: 100px;
      background: rgba(255,255,255,0.06); color: var(--text-muted);
      flex-shrink: 0; margin-left: 8px;
    }}
    .card-translation {{ font-size: 0.82rem; color: var(--text-muted); margin-bottom: 14px; font-style: italic; }}
    .card-category {{
      font-size: 0.7rem; font-weight: 600; text-transform: uppercase;
      letter-spacing: 0.08em; color: #a5b4fc; margin-bottom: 14px;
    }}

    .sim-bars {{ display: flex; flex-direction: column; gap: 6px; }}
    .sim-row {{ display: flex; align-items: center; gap: 8px; font-size: 0.75rem; }}
    .sim-label {{ width: 130px; color: var(--text-muted); flex-shrink: 0; }}
    .sim-bar-track {{
      flex: 1; height: 5px; background: rgba(255,255,255,0.06);
      border-radius: 3px; overflow: hidden;
    }}
    .sim-bar-fill {{
      height: 100%; border-radius: 3px;
      background: linear-gradient(90deg, var(--accent), var(--accent2));
      transition: width 0.6s cubic-bezier(0.4,0,0.2,1);
    }}
    .sim-val {{
      font-size: 0.72rem; font-weight: 600;
      font-family: 'JetBrains Mono', monospace;
      color: var(--text); width: 40px; text-align: right; flex-shrink: 0;
    }}

    .card-footer {{ display: flex; align-items: center; justify-content: space-between; margin-top: 14px; }}
    .distortion-badge {{
      display: flex; align-items: center; gap: 6px;
      font-size: 0.78rem; font-weight: 700;
    }}
    .sev-pill {{
      padding: 3px 12px; border-radius: 100px;
      font-size: 0.7rem; font-weight: 700; letter-spacing: 0.05em;
      text-transform: uppercase; color: #fff;
      background: var(--sev-color);
    }}
    .click-hint {{ font-size: 0.7rem; color: var(--text-muted); }}

    /* ── Leaderboard ──────────────────────────────────────────────────────── */
    .leaderboard-list {{ display: flex; flex-direction: column; gap: 10px; }}
    .lb-item {{
      display: flex; align-items: center; gap: 16px;
      padding: 16px 20px; border-radius: var(--radius-sm);
      background: var(--surface); border: 1px solid var(--border);
      transition: var(--transition); cursor: pointer;
    }}
    .lb-item:hover {{ border-color: rgba(99,102,241,0.3); transform: translateX(4px); }}
    .lb-rank {{
      font-size: 1.2rem; font-weight: 900; letter-spacing: -0.04em;
      color: var(--text-muted); width: 36px; text-align: center; flex-shrink: 0;
    }}
    .lb-rank.top3 {{ color: var(--gold); }}
    .lb-info {{ flex: 1; min-width: 0; }}
    .lb-word {{ font-weight: 700; font-size: 0.95rem; }}
    .lb-lang {{ font-size: 0.72rem; color: var(--text-muted); }}
    .lb-bar-wrap {{ width: 200px; flex-shrink: 0; }}
    .lb-bar-track {{
      height: 8px; background: rgba(255,255,255,0.06);
      border-radius: 4px; overflow: hidden; margin-bottom: 4px;
    }}
    .lb-bar-fill {{ height: 100%; border-radius: 4px; }}
    .lb-score {{
      font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
      font-weight: 600; text-align: right;
    }}

    /* ── Modal ────────────────────────────────────────────────────────────── */
    .modal-overlay {{
      display: none; position: fixed; inset: 0; z-index: 200;
      background: rgba(0,0,0,0.75); backdrop-filter: blur(8px);
      align-items: center; justify-content: center; padding: 24px;
    }}
    .modal-overlay.open {{ display: flex; }}
    .modal {{
      background: var(--bg2); border: 1px solid rgba(99,102,241,0.3);
      border-radius: 24px; max-width: 680px; width: 100%;
      max-height: 90vh; overflow-y: auto;
      box-shadow: 0 40px 120px rgba(0,0,0,0.6), 0 0 0 1px rgba(99,102,241,0.1);
      animation: modalIn 0.3s cubic-bezier(0.4,0,0.2,1);
    }}
    @keyframes modalIn {{
      from {{ opacity:0; transform: scale(0.94) translateY(16px); }}
      to   {{ opacity:1; transform: scale(1) translateY(0); }}
    }}
    .modal-header {{
      padding: 28px 32px 0;
      display: flex; align-items: flex-start; justify-content: space-between;
    }}
    .modal-close {{
      background: var(--surface2); border: 1px solid var(--border);
      color: var(--text); width: 36px; height: 36px; border-radius: 50%;
      font-size: 1.1rem; cursor: pointer; transition: var(--transition);
      display: flex; align-items: center; justify-content: center;
      flex-shrink: 0; line-height: 1;
    }}
    .modal-close:hover {{ background: var(--surface); border-color: var(--accent); }}
    .modal-body {{ padding: 24px 32px 32px; }}
    .modal-word {{ font-size: 1.8rem; font-weight: 900; letter-spacing: -0.03em; }}
    .modal-script {{
      font-size: 1.3rem; color: var(--text-muted); margin-bottom: 4px;
    }}
    .modal-lang-cat {{ display: flex; gap: 8px; margin-bottom: 20px; flex-wrap: wrap; }}

    .tri-grid {{
      display: grid; grid-template-columns: repeat(3,1fr); gap: 12px; margin: 20px 0;
    }}
    .tri-cell {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius-sm); padding: 16px;
      text-align: center;
    }}
    .tri-val {{
      font-size: 1.8rem; font-weight: 800; letter-spacing: -0.04em;
      font-family: 'JetBrains Mono', monospace;
    }}
    .tri-label {{ font-size: 0.7rem; color: var(--text-muted); margin-top: 4px; line-height: 1.4; }}

    .context-box {{
      background: rgba(99,102,241,0.06); border: 1px solid rgba(99,102,241,0.15);
      border-radius: var(--radius-sm); padding: 18px;
      font-size: 0.88rem; line-height: 1.7; color: var(--text-muted);
      margin: 16px 0;
    }}
    .context-box strong {{ color: var(--text); }}

    .translation-row {{
      display: flex; gap: 12px; margin-bottom: 16px; flex-wrap: wrap;
    }}
    .trans-cell {{
      flex: 1; min-width: 200px;
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius-sm); padding: 14px;
    }}
    .trans-cell-label {{ font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-muted); margin-bottom: 6px; }}
    .trans-cell-val {{ font-size: 0.9rem; font-weight: 600; }}

    .distortion-meter {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius-sm); padding: 20px; margin-top: 16px;
    }}
    .meter-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }}
    .meter-label {{ font-size: 0.85rem; font-weight: 700; }}
    .meter-track {{
      height: 12px; background: rgba(255,255,255,0.06);
      border-radius: 6px; overflow: hidden; margin-bottom: 8px;
    }}
    .meter-fill {{
      height: 100%; border-radius: 6px;
      background: linear-gradient(90deg, var(--low), var(--medium), var(--high), var(--critical));
    }}
    .meter-ticks {{
      display: flex; justify-content: space-between;
      font-size: 0.68rem; color: var(--text-muted);
    }}

    /* ── Explanation box ──────────────────────────────────────────────────── */
    .explain-box {{
      background: rgba(245,158,11,0.05); border: 1px solid rgba(245,158,11,0.2);
      border-radius: var(--radius-sm); padding: 18px; margin-top: 16px;
    }}
    .explain-title {{
      font-size: 0.75rem; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.08em; color: var(--gold); margin-bottom: 8px;
    }}
    .explain-text {{ font-size: 0.83rem; line-height: 1.65; color: var(--text-muted); }}

    /* ── Footer ───────────────────────────────────────────────────────────── */
    footer {{
      border-top: 1px solid var(--border); padding: 40px 0; margin-top: 80px;
      text-align: center; color: var(--text-muted); font-size: 0.8rem;
    }}
    footer a {{ color: #a5b4fc; text-decoration: none; }}

    /* ── Scrollbar ────────────────────────────────────────────────────────── */
    ::-webkit-scrollbar {{ width: 6px; }}
    ::-webkit-scrollbar-track {{ background: transparent; }}
    ::-webkit-scrollbar-thumb {{ background: rgba(255,255,255,0.1); border-radius: 3px; }}
  </style>
</head>
<body>
<div class="page">

  <!-- Nav -->
  <nav>
    <span class="nav-logo">🪬 Cultural Blind Spots</span>
    <span class="nav-badge">AI EMBEDDING ANALYSIS</span>
    <span class="nav-meta">Model: {_escape(model_name)} &nbsp;·&nbsp; Generated {_escape(generated_at)}</span>
  </nav>

  <div class="container">

    <!-- Hero -->
    <section class="hero">
      <div class="hero-eyebrow">🇮🇳 Indian Language Cultural Analysis</div>
      <h1>Where AI Loses<br/><span>Cultural Meaning</span></h1>
      <p class="hero-sub">
        This dashboard measures how well AI embedding models preserve the semantic
        richness of culturally unique Indian words across Hindi, Tamil, Telugu, Bengali,
        Marathi, Kannada, Malayalam, Punjabi, and Urdu — using Cosine Similarity to
        quantify translation distortion.
      </p>

      <!-- Stats -->
      <div class="stats-grid">
        <div class="stat-card">
          <div class="stat-value">{n_words}</div>
          <div class="stat-label">Words Analysed</div>
        </div>
        <div class="stat-card">
          <div class="stat-value">{avg_dist:.3f}</div>
          <div class="stat-label">Avg Distortion</div>
        </div>
        <div class="stat-card">
          <div class="stat-value">{max_dist:.3f}</div>
          <div class="stat-label">Peak Distortion</div>
        </div>
        <div class="stat-card">
          <div class="stat-value">{n_critical}</div>
          <div class="stat-label">Critical Blind Spots</div>
        </div>
        <div class="stat-card">
          <div class="stat-value">{summary['severity_counts'].get('HIGH',0) + n_critical}</div>
          <div class="stat-label">High + Critical</div>
        </div>
        <div class="stat-card">
          <div class="stat-value">{summary['severity_counts'].get('LOW',0)}</div>
          <div class="stat-label">Low Distortion</div>
        </div>
      </div>
    </section>

    <!-- Charts Row 1 -->
    <section class="section">
      <div class="section-header">
        <div class="section-tag">Visualisation</div>
        <h2 class="section-title">Distortion at a Glance</h2>
        <p class="section-desc">
          Scatter plot shows each word's position in cosine-similarity space.
          Radar shows average distortion per language.
        </p>
      </div>

      <div class="chart-grid">
        <!-- Scatter -->
        <div class="chart-card full">
          <div class="chart-title">Semantic Preservation Scatter</div>
          <div class="chart-subtitle">
            X = cosine(original, english translation) &nbsp;·&nbsp;
            Y = cosine(original, back-translation) &nbsp;·&nbsp;
            Top-right corner = perfect preservation
          </div>
          <div class="severity-legend">
            <div class="sev-item"><div class="sev-dot" style="background:#22c55e"></div> LOW distortion</div>
            <div class="sev-item"><div class="sev-dot" style="background:#eab308"></div> MEDIUM distortion</div>
            <div class="sev-item"><div class="sev-dot" style="background:#f97316"></div> HIGH distortion</div>
            <div class="sev-item"><div class="sev-dot" style="background:#ef4444"></div> CRITICAL blind spot</div>
          </div>
          <div class="chart-wrap tall">
            <canvas id="scatterChart"></canvas>
          </div>
        </div>

        <!-- Radar -->
        <div class="chart-card">
          <div class="chart-title">Distortion by Language</div>
          <div class="chart-subtitle">Average distortion score per language (higher = worse)</div>
          <div class="chart-wrap">
            <canvas id="radarChart"></canvas>
          </div>
        </div>

        <!-- Bar -->
        <div class="chart-card">
          <div class="chart-title">Distortion by Category</div>
          <div class="chart-subtitle">Which cultural domains suffer most from AI blind spots</div>
          <div class="chart-wrap">
            <canvas id="categoryChart"></canvas>
          </div>
        </div>
      </div>
    </section>

    <!-- Word Cards -->
    <section class="section">
      <div class="section-header">
        <div class="section-tag">Explore</div>
        <h2 class="section-title">All Analysed Words</h2>
        <p class="section-desc">Click any card to see the full cosine-similarity triangle and cultural context.</p>
      </div>

      <div class="filter-bar" id="filterBar">
        <button class="filter-btn active" onclick="setFilter('all',this)" id="btn-all">All</button>
        <button class="filter-btn" onclick="setFilter('sev-CRITICAL',this)" id="btn-critical">🔴 Critical</button>
        <button class="filter-btn" onclick="setFilter('sev-HIGH',this)" id="btn-high">🟠 High</button>
        <button class="filter-btn" onclick="setFilter('sev-MEDIUM',this)" id="btn-medium">🟡 Medium</button>
        <button class="filter-btn" onclick="setFilter('sev-LOW',this)" id="btn-low">🟢 Low</button>
        <input class="search-box" id="searchBox" placeholder="Search words, languages…" oninput="applyFilters()"/>
        <span class="filter-count" id="filterCount"></span>
      </div>

      <div class="words-grid" id="wordsGrid"></div>
    </section>

    <!-- Leaderboard -->
    <section class="section">
      <div class="section-header">
        <div class="section-tag">Leaderboard</div>
        <h2 class="section-title">Top 10 Cultural Blind Spots</h2>
        <p class="section-desc">Words where AI embedding models suffer the greatest semantic distortion.</p>
      </div>
      <div class="leaderboard-list" id="leaderboard"></div>
    </section>

  </div><!-- /container -->

  <footer>
    <div class="container">
      <p>
        Built with <strong>sentence-transformers/{_escape(model_name.split('/')[-1])}</strong> &nbsp;·&nbsp;
        Cosine Similarity analysis &nbsp;·&nbsp;
        <a href="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2" target="_blank">Model Card ↗</a>
        &nbsp;·&nbsp; Generated {_escape(generated_at)}
      </p>
      <p style="margin-top:8px;font-size:0.72rem;">
        Distortion Score = 1 − mean(cosine(original, english), cosine(original, back-translation))
      </p>
    </div>
  </footer>
</div>

<!-- Modal -->
<div class="modal-overlay" id="modalOverlay" onclick="closeModal(event)">
  <div class="modal" id="modal">
    <div class="modal-header">
      <div>
        <div class="modal-script" id="modalScript"></div>
        <div class="modal-word" id="modalWord"></div>
        <div class="modal-lang-cat" id="modalLangCat"></div>
      </div>
      <button class="modal-close" onclick="closeModalDirect()">✕</button>
    </div>
    <div class="modal-body" id="modalBody"></div>
  </div>
</div>

<script>
/* ── Data ──────────────────────────────────────────────────────────────────── */
const WORDS   = {words_json};
const SUMMARY = {summary_json};

const SEV_COLOR = {{
  LOW:      '#22c55e',
  MEDIUM:   '#eab308',
  HIGH:     '#f97316',
  CRITICAL: '#ef4444',
}};

/* ── Chart defaults ─────────────────────────────────────────────────────────── */
Chart.defaults.color          = '#94a3b8';
Chart.defaults.borderColor    = 'rgba(255,255,255,0.06)';
Chart.defaults.font.family    = 'Inter';

/* ── Scatter Chart ──────────────────────────────────────────────────────────── */
(function buildScatter() {{
  const datasets = {scatter_ds_json};
  new Chart(document.getElementById('scatterChart'), {{
    type: 'scatter',
    data: {{ datasets }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{
        legend: {{ position: 'top', labels: {{ padding: 20, usePointStyle: true }} }},
        tooltip: {{
          callbacks: {{
            label: ctx => {{
              const d = ctx.raw;
              return [
                ` ${{d.label}}`,
                ` Orig↔EN: ${{d.x.toFixed(3)}}`,
                ` Orig↔Back: ${{d.y.toFixed(3)}}`,
                ` Distortion: ${{d.distortion.toFixed(3)}}`,
              ];
            }}
          }}
        }}
      }},
      scales: {{
        x: {{
          title: {{ display: true, text: 'Cosine(Original ↔ English Translation)', color: '#64748b' }},
          min: 0, max: 1,
          grid: {{ color: 'rgba(255,255,255,0.04)' }},
        }},
        y: {{
          title: {{ display: true, text: 'Cosine(Original ↔ Back-Translation)', color: '#64748b' }},
          min: 0, max: 1,
          grid: {{ color: 'rgba(255,255,255,0.04)' }},
        }},
      }},
    }},
  }});
}})();

/* ── Radar Chart ────────────────────────────────────────────────────────────── */
(function buildRadar() {{
  const labels = {json.dumps(lang_labels)};
  const scores = {json.dumps(lang_scores)};
  new Chart(document.getElementById('radarChart'), {{
    type: 'radar',
    data: {{
      labels,
      datasets: [{{
        label: 'Avg Distortion',
        data: scores,
        backgroundColor: 'rgba(99,102,241,0.15)',
        borderColor: '#6366f1',
        borderWidth: 2,
        pointBackgroundColor: '#6366f1',
        pointRadius: 4,
      }}],
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{ legend: {{ display: false }} }},
      scales: {{
        r: {{
          min: 0, max: 0.6,
          grid: {{ color: 'rgba(255,255,255,0.06)' }},
          angleLines: {{ color: 'rgba(255,255,255,0.06)' }},
          ticks: {{ backdropColor: 'transparent', stepSize: 0.1 }},
        }},
      }},
    }},
  }});
}})();

/* ── Category Bar Chart ─────────────────────────────────────────────────────── */
(function buildCategory() {{
  const labels = {json.dumps(cat_labels)};
  const scores = {json.dumps(cat_scores)};
  const colors = scores.map(s =>
    s < 0.15 ? '#22c55e' : s < 0.30 ? '#eab308' : s < 0.50 ? '#f97316' : '#ef4444'
  );
  new Chart(document.getElementById('categoryChart'), {{
    type: 'bar',
    data: {{
      labels,
      datasets: [{{
        label: 'Avg Distortion',
        data: scores,
        backgroundColor: colors,
        borderRadius: 6,
        borderSkipped: false,
      }}],
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      indexAxis: 'y',
      plugins: {{ legend: {{ display: false }} }},
      scales: {{
        x: {{ min: 0, max: 0.8, grid: {{ color: 'rgba(255,255,255,0.04)' }} }},
        y: {{ grid: {{ display: false }} }},
      }},
    }},
  }});
}})();

/* ── Word Cards ─────────────────────────────────────────────────────────────── */
let currentFilter = 'all';

function buildCards() {{
  const grid = document.getElementById('wordsGrid');
  grid.innerHTML = '';
  WORDS.forEach((w, i) => {{
    const card = document.createElement('div');
    card.className = 'word-card';
    card.dataset.idx  = i;
    card.dataset.sev  = 'sev-' + w.severity;
    card.dataset.lang = w.language;
    card.dataset.search = (w.word + ' ' + w.language + ' ' + w.romanized + ' ' + w.category).toLowerCase();
    card.style.setProperty('--sev-color', SEV_COLOR[w.severity]);
    card.innerHTML = `
      <div class="card-header">
        <div>
          <div class="card-word">${{w.word}}</div>
        </div>
        <span class="card-lang">${{w.language}}</span>
      </div>
      <div class="card-category">${{w.category}}</div>
      <div class="card-translation">"${{w.english_translation}}"</div>
      <div class="sim-bars">
        ${{simBar('Orig ↔ EN', w.sim_orig_en)}}
        ${{simBar('Orig ↔ Back', w.sim_orig_back)}}
        ${{simBar('EN ↔ Back', w.sim_en_back)}}
      </div>
      <div class="card-footer">
        <div class="distortion-badge">
          <span style="font-family:'JetBrains Mono',monospace;font-size:0.85rem;font-weight:700;">${{w.distortion_score.toFixed(3)}}</span>
          <span class="sev-pill" style="background:${{SEV_COLOR[w.severity]}}">${{w.severity}}</span>
        </div>
        <span class="click-hint">Click for details →</span>
      </div>
    `;
    card.onclick = () => openModal(i);
    grid.appendChild(card);
  }});
  applyFilters();
}}

function simBar(label, val) {{
  const pct = (Math.max(0, Math.min(1, val)) * 100).toFixed(1);
  return `
    <div class="sim-row">
      <span class="sim-label">${{label}}</span>
      <div class="sim-bar-track"><div class="sim-bar-fill" style="width:${{pct}}%"></div></div>
      <span class="sim-val">${{val.toFixed(3)}}</span>
    </div>
  `;
}}

function setFilter(filter, btn) {{
  currentFilter = filter;
  document.querySelectorAll('#filterBar .filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  applyFilters();
}}

function applyFilters() {{
  const query = document.getElementById('searchBox').value.toLowerCase();
  let visible = 0;
  document.querySelectorAll('.word-card').forEach(card => {{
    const sevMatch = currentFilter === 'all' || card.dataset.sev === currentFilter;
    const searchMatch = !query || card.dataset.search.includes(query);
    if (sevMatch && searchMatch) {{ card.classList.remove('hidden'); visible++; }}
    else {{ card.classList.add('hidden'); }}
  }});
  document.getElementById('filterCount').textContent = `Showing ${{visible}} of ${{WORDS.length}} words`;
}}

/* ── Leaderboard ─────────────────────────────────────────────────────────────── */
function buildLeaderboard() {{
  const lb = document.getElementById('leaderboard');
  const worst = [...WORDS].sort((a,b) => b.distortion_score - a.distortion_score).slice(0,10);
  worst.forEach((w, i) => {{
    const pct = (w.distortion_score / 0.8 * 100).toFixed(1);
    const div = document.createElement('div');
    div.className = 'lb-item';
    div.onclick = () => openModal(WORDS.indexOf(w));
    div.innerHTML = `
      <div class="lb-rank ${{i < 3 ? 'top3' : ''}}">#${{i+1}}</div>
      <div class="lb-info">
        <div class="lb-word">${{w.word}}</div>
        <div class="lb-lang">${{w.language}} · ${{w.category}}</div>
      </div>
      <div class="lb-bar-wrap">
        <div class="lb-bar-track">
          <div class="lb-bar-fill" style="width:${{pct}}%;background:${{SEV_COLOR[w.severity]}}"></div>
        </div>
        <div class="lb-score" style="color:${{SEV_COLOR[w.severity]}}">${{w.distortion_score.toFixed(4)}}</div>
      </div>
    `;
    lb.appendChild(div);
  }});
}}

/* ── Modal ───────────────────────────────────────────────────────────────────── */
function openModal(idx) {{
  const w = WORDS[idx];
  const overlay = document.getElementById('modalOverlay');
  document.getElementById('modalScript').textContent = w.script || '';
  document.getElementById('modalWord').textContent   = w.word;
  document.getElementById('modalLangCat').innerHTML  = `
    <span class="sev-pill" style="background:rgba(99,102,241,0.3);color:#a5b4fc;">${{w.language}}</span>
    <span class="sev-pill" style="background:rgba(245,158,11,0.2);color:#fbbf24;">${{w.category}}</span>
    <span class="sev-pill" style="background:${{SEV_COLOR[w.severity]}}">${{w.severity_emoji}} ${{w.severity}}</span>
  `;

  const scoreColor = SEV_COLOR[w.severity];
  document.getElementById('modalBody').innerHTML = `
    <div class="translation-row">
      <div class="trans-cell">
        <div class="trans-cell-label">English Translation</div>
        <div class="trans-cell-val">${{w.english_translation}}</div>
      </div>
      <div class="trans-cell">
        <div class="trans-cell-label">Back-Translation</div>
        <div class="trans-cell-val">${{w.back_translation}}</div>
      </div>
    </div>

    <div class="tri-grid">
      <div class="tri-cell">
        <div class="tri-val" style="color:${{w.sim_orig_en < 0.5 ? '#f97316' : '#22c55e'}}">${{w.sim_orig_en.toFixed(3)}}</div>
        <div class="tri-label">Cosine<br/>Original ↔ English</div>
      </div>
      <div class="tri-cell">
        <div class="tri-val" style="color:${{w.sim_orig_back < 0.5 ? '#f97316' : '#22c55e'}}">${{w.sim_orig_back.toFixed(3)}}</div>
        <div class="tri-label">Cosine<br/>Original ↔ Back-Trans</div>
      </div>
      <div class="tri-cell">
        <div class="tri-val" style="color:#a5b4fc">${{w.sim_en_back.toFixed(3)}}</div>
        <div class="tri-label">Cosine<br/>English ↔ Back-Trans</div>
      </div>
    </div>

    <div class="distortion-meter">
      <div class="meter-header">
        <span class="meter-label">Distortion Score</span>
        <span style="font-family:'JetBrains Mono',monospace;font-weight:700;color:${{scoreColor}}">${{w.distortion_score.toFixed(4)}}</span>
      </div>
      <div class="meter-track">
        <div class="meter-fill" style="width:${{(w.distortion_score * 100).toFixed(1)}}%"></div>
      </div>
      <div class="meter-ticks">
        <span>0.0 (Perfect)</span><span>0.15</span><span>0.30</span><span>0.50</span><span>1.0 (Total Loss)</span>
      </div>
    </div>

    <div class="context-box">
      <strong>Cultural Context:</strong><br/>${{w.cultural_context}}
    </div>

    <div class="explain-box">
      <div class="explain-title">🔬 What does this score mean?</div>
      <div class="explain-text">
        The distortion score of <strong>${{w.distortion_score.toFixed(4)}}</strong> means the AI embedding model
        places "${{w.word}}" and its English translation "<em>${{w.english_translation}}</em>"
        at a cosine distance implying <strong>${{((1 - w.sim_orig_en)*100).toFixed(1)}}% directional divergence</strong>
        in 384-dimensional semantic space. This is a mathematical fingerprint of cultural information loss —
        the model's internal representation of this word fails to capture the full cultural meaning conveyed
        by native speakers.
      </div>
    </div>
  `;

  overlay.classList.add('open');
  document.body.style.overflow = 'hidden';
}}

function closeModal(e) {{
  if (e.target === document.getElementById('modalOverlay')) closeModalDirect();
}}
function closeModalDirect() {{
  document.getElementById('modalOverlay').classList.remove('open');
  document.body.style.overflow = '';
}}
document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeModalDirect(); }});

/* ── Init ──────────────────────────────────────────────────────────────────── */
buildCards();
buildLeaderboard();
</script>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n✅ Dashboard written → {output_path}")
    return output_path
