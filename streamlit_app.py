"""
streamlit_app.py — Cultural Blind Spots Dashboard
Loads pre-computed cosine similarity results from words_data.json.
No model download, no torch — works instantly on free hosting.
"""

import streamlit as st
import json
import os
import pandas as pd

st.set_page_config(
    page_title="Cultural Blind Spots — Indian Language AI Audit",
    page_icon="🪬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');
html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
.hero-title {
    font-size: 2.8rem; font-weight: 900; letter-spacing: -0.04em;
    background: linear-gradient(135deg, #818cf8, #c084fc, #f59e0b);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.sub { color: #94a3b8; font-size: 1rem; margin-bottom: 1.5rem; }
div[data-testid="stMetric"] {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 12px; padding: 16px;
}
</style>
""", unsafe_allow_html=True)

# ── Load pre-computed data ────────────────────────────────────────────────────
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "words_data.json")

@st.cache_data
def load_data():
    if not os.path.exists(DATA_FILE):
        return None, None
    with open(DATA_FILE, encoding="utf-8") as f:
        d = json.load(f)
    return d["words"], d["summary"]

words, summary = load_data()

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🪬 Cultural Blind Spots</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub">Auditing AI Embedding Models for Indian Language Cultural Bias '
    '· 9 Languages · Cosine Similarity Analysis</div>',
    unsafe_allow_html=True,
)

if words is None:
    st.error(
        "⚠️ `words_data.json` not found. "
        "Run `python main.py` locally first to generate it, then push to GitHub."
    )
    st.stop()

SEV_EMOJI  = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}
SEV_COLOR  = {"LOW": "#22c55e", "MEDIUM": "#eab308", "HIGH": "#f97316", "CRITICAL": "#ef4444"}

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Filters")
    sev_filter = st.multiselect(
        "Severity",
        ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
        default=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
    )
    all_langs = sorted(set(w["language"] for w in words))
    lang_filter = st.multiselect("Language", all_langs, default=all_langs)
    search = st.text_input("Search word / category…", "")

    st.divider()
    st.markdown("""
**📐 How it works**

For each Indian word three embeddings are computed:
- `v_orig` — original word
- `v_en` — English translation
- `v_back` — back-translation

**Distortion Score**
`D = 1 − mean(cos(v_orig, v_en), cos(v_orig, v_back))`

| Score | Severity |
|-------|---------|
| < 0.15 | 🟢 LOW |
| 0.15–0.30 | 🟡 MEDIUM |
| 0.30–0.50 | 🟠 HIGH |
| ≥ 0.50 | 🔴 CRITICAL |

🔗 [GitHub](https://github.com/hawkinggradia-commits/cultural-blind-spots)
    """)

# ── Metrics row ───────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Words Analysed",  summary["total_words"])
c2.metric("Avg Distortion",  f"{summary['avg_distortion']:.3f}")
c3.metric("Peak Distortion", f"{summary['max_distortion']:.3f}")
c4.metric("🔴 Critical",      summary["severity_counts"].get("CRITICAL", 0))
c5.metric("🟢 Low",           summary["severity_counts"].get("LOW", 0))

st.divider()

# ── Charts ────────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Distortion by Language")
    df_lang = (
        pd.DataFrame(summary["by_language"].items(), columns=["Language", "Avg Distortion"])
        .sort_values("Avg Distortion", ascending=False)
    )
    st.bar_chart(df_lang.set_index("Language"), use_container_width=True, height=300)

with col2:
    st.subheader("🏷️ Distortion by Category")
    df_cat = (
        pd.DataFrame(summary["by_category"].items(), columns=["Category", "Avg Distortion"])
        .sort_values("Avg Distortion", ascending=False)
    )
    st.bar_chart(df_cat.set_index("Category"), use_container_width=True, height=300)

# ── Scatter ───────────────────────────────────────────────────────────────────
st.subheader("🔵 Semantic Preservation Scatter")
st.caption(
    "X = cosine(original ↔ English)  ·  "
    "Y = cosine(original ↔ back-translation)  ·  "
    "Top-right corner = perfect preservation"
)
df_scatter = pd.DataFrame([{
    "Word": w["word"],
    "Language": w["language"],
    "sim_orig_en (X)":   w["sim_orig_en"],
    "sim_orig_back (Y)": w["sim_orig_back"],
    "Distortion":        w["distortion_score"],
    "Severity":          w["severity"],
} for w in words])
st.scatter_chart(
    df_scatter,
    x="sim_orig_en (X)",
    y="sim_orig_back (Y)",
    color="Severity",
    size="Distortion",
    use_container_width=True,
    height=400,
)

st.divider()

# ── Leaderboard ───────────────────────────────────────────────────────────────
st.subheader("🏆 Top 10 Cultural Blind Spots")
worst = sorted(words, key=lambda w: w["distortion_score"], reverse=True)[:10]
lb_df = pd.DataFrame([{
    "Rank":       i + 1,
    "Word":       w["word"],
    "Language":   w["language"],
    "Category":   w["category"],
    "Orig ↔ EN":  round(w["sim_orig_en"],   4),
    "Orig ↔ Back":round(w["sim_orig_back"], 4),
    "Distortion": round(w["distortion_score"], 4),
    "Severity":   f'{SEV_EMOJI[w["severity"]]} {w["severity"]}',
} for i, w in enumerate(worst)])
st.dataframe(lb_df, use_container_width=True, hide_index=True)

st.divider()

# ── Word Explorer ─────────────────────────────────────────────────────────────
st.subheader("🔍 Explore All Words")

filtered = [
    w for w in words
    if w["severity"] in sev_filter
    and w["language"] in lang_filter
    and (not search or search.lower() in (w["word"] + w["language"] + w["category"]).lower())
]
st.caption(f"Showing {len(filtered)} of {len(words)} words")

for w in filtered:
    with st.expander(
        f'{SEV_EMOJI[w["severity"]]}  **{w["word"]}**  ·  {w["language"]}  ·  '
        f'Distortion: `{w["distortion_score"]:.4f}`  ·  {w["severity"]}'
    ):
        ca, cb, cc = st.columns(3)
        ca.metric("Orig ↔ English",    f'{w["sim_orig_en"]:.4f}')
        cb.metric("Orig ↔ Back-Trans", f'{w["sim_orig_back"]:.4f}')
        cc.metric("EN ↔ Back-Trans",   f'{w["sim_en_back"]:.4f}')

        st.markdown(f'**Category:** {w["category"]}')
        st.markdown(f'**English Translation:** _{w["english_translation"]}_')
        st.markdown(f'**Back-Translation:** _{w["back_translation"]}_')
        st.info(f'**Cultural Context:** {w["cultural_context"]}')

        score = w["distortion_score"]
        st.markdown(
            f'**What this score means:** A distortion of `{score:.4f}` means the AI places '
            f'*{w["word"]}* and its English translation at a cosine angle implying '
            f'**{(1 - w["sim_orig_en"]) * 100:.1f}% directional divergence** '
            f'in 384-dimensional semantic space — a mathematical fingerprint of cultural information loss.'
        )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center><small>Model: <code>sentence-transformers/all-MiniLM-L6-v2</code> · "
    "Results pre-computed locally · "
    "<a href='https://github.com/hawkinggradia-commits/cultural-blind-spots'>GitHub</a>"
    "</small></center>",
    unsafe_allow_html=True,
)
