# 🪬 Cultural Blind Spots: Auditing AI Embedding Models for Indian Language Semantic Drift

<div align="center">

![Banner](https://img.shields.io/badge/Status-Active%20Research-6366f1?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-sentence--transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)

**A rigorous, open-source pipeline that quantifies how Western-centric AI embedding models systematically flatten the cultural depth of Indian language words — using vector mathematics.**

[🚀 **Live Demo →**](https://cultural-blind09-spots.streamlit.app) &nbsp;&nbsp;|&nbsp;&nbsp; [📄 **Research Paper →**](roadmap_outputs/research_paper_final.md) &nbsp;&nbsp;|&nbsp;&nbsp; [📊 **Dataset →**](dataset.py)

</div>

---

## 🌍 The Problem

When an AI model processes the Hindi word **जुगाड़** (*jugaad*), it translates it to "a hack or workaround." But jugaad is not a hack — it is an entire **philosophy of frugal innovation**, a cultural lens that has influenced global business strategy. The English word "hack" carries none of this weight.

This semantic collapse — from culturally rich to culturally thin — is not an edge case. It is **systematic**, measurable, and quantifiable using the mathematical tools of Natural Language Processing.

This project audits 50+ culturally unique Indian words across **9 languages** (Hindi, Tamil, Telugu, Bengali, Marathi, Kannada, Malayalam, Punjabi, Urdu) and measures exactly how much meaning is lost when Western LLMs process them.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     INPUT: Cultural Dataset                      │
│   50+ Indian words · 9 languages · 6 cultural categories        │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                  EMBEDDING ENGINE                                │
│                                                                  │
│   Strategy 1: sentence-transformers (local, offline)            │
│   Strategy 2: HuggingFace Inference API (free tier)             │
│   Strategy 3: Random vectors (demo/test fallback)               │
│                                                                  │
│   Output: 384-dimensional float32 vectors per text string        │
└─────────────────────┬─────────────────────────────────────────┘
                      │
          ┌───────────┼───────────┐
          ▼           ▼           ▼
    v_original    v_english   v_back_trans
   (native word) (EN transl.) (back-transl.)
          │           │           │
          └───────────┼───────────┘
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│              COSINE SIMILARITY TRIANGLE                          │
│                                                                  │
│   sim_orig_en   = cosine(v_original, v_english)                 │
│   sim_orig_back = cosine(v_original, v_back_trans)              │
│   sim_en_back   = cosine(v_english,  v_back_trans)              │
│                                                                  │
│   Distortion Score = 1 − mean(sim_orig_en, sim_orig_back)       │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│              INTERACTIVE DASHBOARD                               │
│                                                                  │
│   • Scatter plot (semantic preservation space)                   │
│   • Radar chart (distortion by language)                        │
│   • Category heatmap (Philosophy vs Emotions vs Rituals…)       │
│   • Word cards with cosine triangle detail                       │
│   • Leaderboard of worst cultural blind spots                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📐 The Mathematics: Cosine Similarity Explained

Embedding models convert text into high-dimensional vectors — points in mathematical space where **direction encodes meaning**. Words with similar meanings point in similar directions.

**Cosine Similarity** measures the angle between two vectors:

$$\text{similarity}(A, B) = \cos(\theta) = \frac{A \cdot B}{\|A\| \cdot \|B\|}$$

- **1.0** → Vectors point in identical directions → perfect meaning preservation  
- **0.0** → Vectors are perpendicular → no semantic relationship  
- **−1.0** → Vectors point in opposite directions → opposite meanings  

### The Three-Way Distortion Triangle

For each Indian word, we compute three similarity scores forming a **semantic triangle**:

```
           Original Word (e.g., "dharma / धर्म")
                    /            \
    sim_orig_en    /              \  sim_orig_back
                  /                \
       English Translation    Back-Translation
       ("religion or duty")   ("moral duty or law")
                  \                /
                   \  sim_en_back /
                    \            /
                     ────────────
```

**Distortion Score** = `1 − mean(sim_orig_en, sim_orig_back)`

This captures how far the model's internal representation drifts from the original cultural meaning during the translation round-trip.

### Severity Thresholds

| Score Range | Severity | Interpretation |
|-------------|----------|---------------|
| `< 0.15` | 🟢 **LOW** | AI preserves meaning well — minimal cultural loss |
| `0.15–0.30` | 🟡 **MEDIUM** | Noticeable semantic drift — some cultural nuance lost |
| `0.30–0.50` | 🟠 **HIGH** | Significant cultural information loss |
| `> 0.50` | 🔴 **CRITICAL** | Severe blind spot — cultural meaning largely destroyed |

---

## 🌐 Languages & Categories

### Languages Covered
| Language | Script | Example Word |
|----------|--------|-------------|
| Hindi | देवनागरी | jugaad, maya, dharma, karma, moksha |
| Sanskrit | देवनागरी | rasa, atman, karuna, ahimsa, prana |
| Tamil | தமிழ் | paavam, anbu, kalyanam, thiruvizha |
| Telugu | తెలుగు | bava, andham, manchi |
| Bengali | বাংলা | adda, bhalobasha |
| Marathi | मराठी | wari, aabhaal |
| Kannada | ಕನ್ನಡ | naadu, hosa belaku |
| Malayalam | മലയാളം | neypaayasam, onam |
| Punjabi | ਪੰਜਾਬੀ | chardi kala, langar, waheguru |
| Urdu | اردو | gham, ishq, waqt, mehfil |

### Cultural Categories
- **Philosophy** — Dharma, Karma, Moksha, Ahimsa, Jugaad, Chardi Kala
- **Emotions** — Karuna, Gham, Ishq, Paavam, Bhalobasha
- **Relationships** — Seva, Izzat, Adda, Bava, Langar
- **Rituals** — Nazar, Kalyanam, Wari, Onam, Thiruvizha
- **Art & Music** — Rasa, Raag, Jugalbandi, Andham, Mehfil
- **Food & Ritual** — Neypaayasam

---

## 📊 Key Findings

> *Note: These are representative findings. Run the pipeline to generate your specific results.*

**Most Distorted Concepts (expected CRITICAL):**
- **Maya (माया)** — Collapses 3 simultaneous meanings (illusion/love/cosmic enchantment) into one
- **Rasa (रस)** — The entire science of aesthetic emotion reduced to "juice"  
- **Jugaad (जुगाड़)** — A cultural innovation philosophy reduced to "a hack"
- **Ishq (عشق)** — Sufi divine consuming love reduced to "passion"
- **Dharma (धर्म)** — Cosmic moral order reduced to "religion or duty"

**Control Words (expected LOW):**
- **Computer** — Modern technical term, no cultural layering
- **Water** — Universal concrete noun, consistent representation

**Key Insight:** English-centric models (like `all-MiniLM-L6-v2`) show the highest distortion. Switching to `paraphrase-multilingual-MiniLM-L12-v2` reduces distortion — **this contrast is itself a finding** worth discussing in your paper.

---

## 🚀 Quick Start

### Option 1: Local Python Script
```bash
git clone https://github.com/hawkinggradia-commits/cultural-blind-spots.git
cd cultural-blind-spots

pip install -r requirements.txt
streamlit run streamlit_app.py

# Optional CLI report generation:
python main.py
```

### Option 2: Streamlit (Interactive 3-Tab Research Auditor)
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The upgraded Streamlit dashboard runs instantly with zero API keys or PyTorch downloads required:
- **Tab 1 — Drift Auditor:** 5 Quick Demo Presets (Kannada, Hindi, Tamil, Marathi, Telugu vs. English), Live Custom Audit mode with graceful fallback, 3-card KPI row, interactive Plotly N×N cosine similarity heatmap, and sentence-level drift table.
- **Tab 2 — Vector Space Geometry:** Interactive 2D PCA projection (`scikit-learn`) with drift vectors, grouped Category Drift Bar Chart (*Literal Phrases* vs. *Cultural Idioms* vs. *Philosophical Terms*), and script subword-fertility diagnostic.
- **Tab 3 — Methodology & Export:** `st.latex` mathematical definitions (Cosine Similarity, Semantic Drift, Centroid Variance), Tokenization Bias & Limitations note, and one-click CSV/JSON export.

### CLI Options
```bash
python main.py --help

# Use HuggingFace token for higher API rate limits:
python main.py --hf-token hf_xxxxxxxxxxxx

# Compare models (key experiment!):
python main.py --model sentence-transformers/all-MiniLM-L6-v2 --output english_model.html
python main.py --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --output multilingual_model.html
```

---

## 📁 Project Structure

```
cultural-blind-spots/
├── main.py                              # CLI entry point
├── streamlit_app.py                     # Live Streamlit dashboard
├── cultural_blind_spots/
│   ├── dataset.py                       # Curated dataset (50+ words)
│   ├── embeddings.py                    # Embedding engine
│   ├── analysis.py                      # Cosine similarity & scoring
│   └── dashboard_gen.py                 # Standalone HTML dashboard
├── requirements.txt                     # Python dependencies
├── requirements_streamlit.txt           # Streamlit deployment dependencies
└── README.md
```

---

## 🌐 Deploy to the Web (Free)

### Streamlit Community Cloud
1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → select `streamlit_app.py` → Deploy
4. Share your URL: `https://cultural-blind09-spots.streamlit.app`

### Free 24/7 Keep-Alive Automation
This repo includes `.github/workflows/keep_alive.yml` and `scripts/wake_app.py` (Playwright headless Chromium, isolated from `requirements.txt` so Streamlit Community Cloud builds stay fast). Every 6 hours (or manually via **Actions → Run workflow**), it checks whether the app is sleeping, clicks the wake-up button if needed, and confirms `[data-testid="stAppViewContainer"]` loads.

### HuggingFace Spaces
1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces)
2. Select **Streamlit** as the SDK
3. Upload all files → Space auto-deploys

---

## 🔬 Research & Academic Use

This project was developed as original undergraduate-level research into **cultural bias in multilingual NLP systems**. If you use this dataset or methodology in academic work, please cite:

```bibtex
@misc{culturalblindspots2024,
  title     = {Cultural Blind Spots: Quantifying Semantic Drift in Indian Language AI Embeddings},
  author    = {[Your Name]},
  year      = {2024},
  url       = {https://github.com/hawkinggradia-commits/cultural-blind-spots},
  note      = {Open-source research tool}
}
```

**Submitted to:** Journal of Emerging Investigators (JEI) · Journal of High School Science (JHSS)

---

## 🤝 Contributing

Contributions welcome! Especially:
- Additional Indian language words and cultural contexts
- New languages (Odia, Assamese, Gujarati, Sindhi…)
- Alternative embedding models for comparison
- Quantitative validation with native speaker surveys

---

## 📜 License

MIT License — free to use, modify, and distribute with attribution.

---

<div align="center">
Built with ❤️ to preserve the richness of India's linguistic heritage in the age of AI.
</div>
