"""
streamlit_app.py
Live interactive Streamlit dashboard for Cultural Blind Spots analysis.
Deploy free at: https://streamlit.io/cloud  or  https://huggingface.co/spaces

Run locally:
    pip install streamlit sentence-transformers numpy
    streamlit run streamlit_app.py
"""

import streamlit as st
import numpy as np
import sys
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cultural Blind Spots — Indian Language AI Audit",
    page_icon="🪬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .main-title {
    font-size: 2.8rem; font-weight: 900; letter-spacing: -0.04em;
    background: linear-gradient(135deg, #818cf8, #c084fc, #f59e0b);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
  }
  .subtitle { color: #94a3b8; font-size: 1rem; margin-bottom: 2rem; }
  .metric-card {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 12px; padding: 20px; text-align: center;
  }
  .severity-CRITICAL { color: #ef4444; font-weight: 700; }
  .severity-HIGH     { color: #f97316; font-weight: 700; }
  .severity-MEDIUM   { color: #eab308; font-weight: 700; }
  .severity-LOW      { color: #22c55e; font-weight: 700; }
  .word-card {
    background: #0f172a; border: 1px solid #1e293b;
    border-radius: 12px; padding: 16px; margin-bottom: 10px;
  }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.shields.io/badge/Model-MiniLM--L6--v2-6366f1?style=flat-square")
    st.markdown("## ⚙️ Settings")
    model_choice = st.selectbox(
        "Embedding Model",
        [
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "sentence-transformers/all-mpnet-base-v2",
        ],
        help="Multilingual model will show lower distortion — that's the point!"
    )
    hf_token = st.text_input(
        "HuggingFace Token (optional)",
        type="password",
        help="Increases API rate limits. Get free at huggingface.co/settings/tokens"
    )
    run_analysis = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### 🔍 Filter Results")
    severity_filter = st.multiselect(
        "Severity",
        ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
        default=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
    )
    lang_options = [
        "Hindi", "Tamil", "Telugu", "Bengali", "Marathi",
        "Kannada", "Malayalam", "Punjabi", "Urdu", "Sanskrit",
        "Hindi/Urdu", "English (Control)",
    ]
    lang_filter = st.multiselect("Language", lang_options, default=lang_options)

    st.divider()
    st.markdown("""
    **About**
    This tool audits how well AI embedding models preserve cultural meaning
    when translating Indian-language words.

    📐 **Distortion Score** = 1 − mean cosine similarity between
    original word ↔ English translation ↔ back-translation.

    🔗 [GitHub](https://github.com) · [Paper](https://arxiv.org)
    """)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🪬 Cultural Blind Spots</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Auditing AI Embedding Models for Indian Language Cultural Bias · '
    'Powered by Cosine Similarity Analysis</div>',
    unsafe_allow_html=True,
)

# ── Load data & engine (cached) ───────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading embedding model…")
def load_engine(model_name, token):
    # Add the cultural_blind_spots dir to path if running from parent
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    try:
        from embeddings import EmbeddingEngine
        return EmbeddingEngine(model_name=model_name, hf_token=token or None)
    except ImportError:
        st.error("Could not import embeddings.py — make sure it's in the same directory.")
        st.stop()

@st.cache_data(show_spinner="Analysing dataset…")
def run_full_analysis(model_name, token):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    from dataset import INDIAN_CULTURAL_WORDS
    from analysis import analyze_dataset, compute_summary

    engine = load_engine(model_name, token)
    results = analyze_dataset(INDIAN_CULTURAL_WORDS, engine)
    summary = compute_summary(results)
    return results, summary

# ── Run or show placeholder ───────────────────────────────────────────────────
if run_analysis or "results" in st.session_state:
    if run_analysis:
        with st.spinner("Embedding words and computing cosine similarities…"):
            results, summary = run_full_analysis(model_choice, hf_token)
        st.session_state["results"] = results
        st.session_state["summary"] = summary
    else:
        results = st.session_state["results"]
        summary = st.session_state["summary"]

    # ── Top metrics ─────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Words Analysed",   summary["total_words"])
    c2.metric("Avg Distortion",   f"{summary['avg_distortion']:.3f}")
    c3.metric("Peak Distortion",  f"{summary['max_distortion']:.3f}")
    c4.metric("🔴 Critical",       summary["severity_counts"].get("CRITICAL", 0))
    c5.metric("🟢 Low",            summary["severity_counts"].get("LOW", 0))

    st.divider()

    # ── Charts row ──────────────────────────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📊 Distortion by Language")
        lang_data = summary["by_language"]
        # Build a bar chart via streamlit
        import pandas as pd
        df_lang = pd.DataFrame({
            "Language": list(lang_data.keys()),
            "Avg Distortion": list(lang_data.values()),
        }).sort_values("Avg Distortion", ascending=False)
        st.bar_chart(df_lang.set_index("Language"), use_container_width=True, height=300)

    with col_right:
        st.subheader("🏷️ Distortion by Category")
        cat_data = summary["by_category"]
        df_cat = pd.DataFrame({
            "Category": list(cat_data.keys()),
            "Avg Distortion": list(cat_data.values()),
        }).sort_values("Avg Distortion", ascending=False)
        st.bar_chart(df_cat.set_index("Category"), use_container_width=True, height=300)

    # ── Scatter plot ─────────────────────────────────────────────────────────
    st.subheader("🔵 Semantic Preservation Scatter")
    st.caption("X = cosine(original ↔ English translation) · Y = cosine(original ↔ back-translation) · Top-right = perfect preservation")
    import pandas as pd
    scatter_data = pd.DataFrame([{
        "Word": r.word,
        "Language": r.language,
        "Category": r.category,
        "sim_orig_en (X)": r.sim_orig_en,
        "sim_orig_back (Y)": r.sim_orig_back,
        "Distortion": r.distortion_score,
        "Severity": r.severity,
    } for r in results])
    st.scatter_chart(
        scatter_data,
        x="sim_orig_en (X)",
        y="sim_orig_back (Y)",
        color="Severity",
        size="Distortion",
        use_container_width=True,
        height=420,
    )

    st.divider()

    # ── Leaderboard ──────────────────────────────────────────────────────────
    st.subheader("🏆 Top 10 Cultural Blind Spots")
    worst = sorted(results, key=lambda r: r.distortion_score, reverse=True)[:10]
    lb_df = pd.DataFrame([{
        "Rank": i + 1,
        "Word": w.word,
        "Language": w.language,
        "Category": w.category,
        "Orig ↔ EN": round(w.sim_orig_en, 4),
        "Orig ↔ Back": round(w.sim_orig_back, 4),
        "Distortion": round(w.distortion_score, 4),
        "Severity": w.severity,
    } for i, w in enumerate(worst)])
    st.dataframe(lb_df, use_container_width=True, hide_index=True)

    st.divider()

    # ── Word explorer ────────────────────────────────────────────────────────
    st.subheader("🔍 Explore All Words")
    search = st.text_input("Search by word, language, or category…", "")

    filtered = [
        r for r in results
        if r.severity in severity_filter
        and r.language in lang_filter
        and (
            not search
            or search.lower() in r.word.lower()
            or search.lower() in r.language.lower()
            or search.lower() in r.category.lower()
        )
    ]
    st.caption(f"Showing {len(filtered)} of {len(results)} words")

    SEV_EMOJI = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}

    for r in filtered:
        with st.expander(
            f"{SEV_EMOJI[r.severity]}  **{r.word}** · {r.language} · "
            f"Distortion: `{r.distortion_score:.4f}` · {r.severity}"
        ):
            c1, c2, c3 = st.columns(3)
            c1.metric("Orig ↔ English",    f"{r.sim_orig_en:.4f}")
            c2.metric("Orig ↔ Back-Trans",  f"{r.sim_orig_back:.4f}")
            c3.metric("EN ↔ Back-Trans",    f"{r.sim_en_back:.4f}")

            st.markdown(f"**English Translation:** _{r.english_translation}_")
            st.markdown(f"**Back-Translation:** _{r.back_translation}_")
            st.info(f"**Cultural Context:** {r.cultural_context}")
            st.markdown(
                f"**What this score means:** A distortion of `{r.distortion_score:.4f}` "
                f"means the AI embedding model places *{r.word}* and its English translation "
                f"at a cosine angle implying **{((1 - r.sim_orig_en)*100):.1f}% directional divergence** "
                f"in 384-dimensional semantic space — a mathematical fingerprint of cultural information loss."
            )

else:
    # Placeholder state
    st.info("👈 Click **Run Analysis** in the sidebar to start the embedding pipeline.")

    st.markdown("### How it works")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **1️⃣ Embed**
        Three text strings per word are converted to 384-dimensional vectors:
        - Original Indian word
        - English translation
        - Back-translation
        """)
    with col2:
        st.markdown("""
        **2️⃣ Measure**
        Cosine Similarity measures the angle between vectors:

        `sim = (A · B) / (‖A‖ · ‖B‖)`

        Closer to 1.0 = better meaning preservation
        """)
    with col3:
        st.markdown("""
        **3️⃣ Score**
        Distortion Score = `1 − mean(sim_orig_en, sim_orig_back)`

        - 🟢 < 0.15 = LOW
        - 🟡 0.15–0.30 = MEDIUM
        - 🟠 0.30–0.50 = HIGH
        - 🔴 > 0.50 = CRITICAL
        """)

    st.markdown("### Sample words in the dataset")
    sample = [
        ("jugaad (जुगाड़)", "Hindi", "Philosophy", "frugal innovation — not just 'a hack'"),
        ("maya (माया)", "Hindi", "Philosophy", "illusion + love + cosmic enchantment simultaneously"),
        ("rasa (रस)", "Sanskrit", "Art & Music", "the 9 aesthetic emotional essences of art"),
        ("ishq (عشق)", "Urdu", "Emotions", "consuming divine love — far beyond 'passion'"),
        ("adda (আড্ডা)", "Bengali", "Relationships", "intellectual social gathering that shaped the Bengal Renaissance"),
        ("chardi kala (ਚੜ੍ਹਦੀ ਕਲਾ)", "Punjabi", "Philosophy", "eternal optimism as a disciplined spiritual practice"),
    ]
    import pandas as pd
    st.dataframe(
        pd.DataFrame(sample, columns=["Word", "Language", "Category", "Cultural Meaning"]),
        use_container_width=True, hide_index=True,
    )
