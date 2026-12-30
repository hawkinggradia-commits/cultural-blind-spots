# Cultural Blind Spots: Cross-Lingual Semantic Drift Lab

<div align="center">

[![Live Streamlit Lab](https://img.shields.io/badge/Live%20Research%20Lab-Streamlit-C2410C?style=for-the-badge&logo=streamlit&logoColor=white)](https://cultural-blind09-spots.streamlit.app)
[![GitHub Repo](https://img.shields.io/badge/Source%20Code-Public-0F766E?style=for-the-badge&logo=github&logoColor=white)](https://github.com/hawkinggradia-commits/cultural-blind-spots)
[![Keep-Alive](https://img.shields.io/badge/Keep--Alive%20Forever-Active%205h%20Cron-18181B?style=for-the-badge&logo=githubactions&logoColor=white)](.github/workflows/keep_alive_forever.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-78716C?style=for-the-badge)](LICENSE)

**An interactive, Distill.pub-inspired NLP research lab quantifying how English-centric embedding models compress and distort Indian cultural concepts across 9 languages — and how a 1-sentence cultural context anchor restores semantic fidelity.**

**Author:** Somesh Santosh Hadimani

</div>

---

## Core Empirical Finding

Auditing culturally unique Indian kinship, philosophical, and idiomatic terms using the **Three-Way Cosine Similarity Triangle** (*Original → English Pivot → Back-Translation*):

- **`all-MiniLM-L6-v2` (English-Centric Baseline):** **0.8379 mean distortion** across 9 Indian languages (*Kannada, Hindi, Tamil, Telugu, Marathi, Bengali, Malayalam, Gujarati, Punjabi*).
- **Key Mitigation:** Injecting a concise **1-sentence cultural context anchor** across 5-hop round-trip translation snaps decaying embeddings dramatically closer to their authentic human meaning.

---

- **60-Second Guided Research Tour:** Clean, dismissible top walkthrough bar (*Step 1: See a word break* → *Step 2: See why it breaks* → *Step 3: Bridge & repair it*) designed for busy faculty and admissions reviewers.
- **Multilingual UI Toggle:** Switch key headings, Author's Note, tabs, and explanations cleanly between **English**, **ಕನ್ನಡ (Kannada)**, **हिन्दी (Hindi)**, and **தமிழ் (Tamil)** via [`ui_translations.py`](ui_translations.py).
- **Low-Bandwidth / Rural Connection Mode:** Replaces all 8 interactive Plotly charts with crisp lightweight HTML tables and compact inline SVGs ([`low_bandwidth_views.py`](low_bandwidth_views.py)) so students on slow village mobile data can still read the entire research.

## Interactive 8-Tab Research Lab

1. **Tab 1 — Multi-Hop “Semantic Telephone” Simulator & Triangle Lab**
   - Top 4 KPI cards: Baseline Mean Drift (`0.8379`), Angular Meaning Shift ($\theta^\circ$), Mean Tokenization Tax ($\times$), and Anchor Repair Gain (`%`).
   - Animated **5-Hop Decay Trajectory** (Play/Pause + Hop `0→5` slider) across *Native → English → Native* round-trips with a 1-click **“Inject Cultural Context Anchor”** repair toggle.
   - **5-Axis Cultural Fidelity Radar Chart** comparing `all-MiniLM-L6-v2`, `paraphrase-multilingual-MiniLM-L12-v2`, and `IndicBERTv2 / LaBSE` with **Preservation Grades (`A+` to `F`)**.

2. **Tab 2 — Live “Tokenization Tax” X-Ray**
   - Color-coded subword token pills comparing English vs. native Indic scripts, reporting exact **Token Fertility Ratio ($\times$)** and **UTF-8 Byte Inflation**.
   - Offline **Live Custom Sentence Analyzer** (`<20ms`, zero API key) for testing any English or Indic sentence.

3. **Tab 3 — The Universal Cultural Bridge (Cross-Cultural Empathy Map)**
   - Connects 9 untranslatable Indian concepts (*Ooru*, *Viraha*, *Chardi Kala*, *Virundhombal*, *Jivhala*, *Adda*, *Mamakaram*, *Gathikedu*, *Aparigraha*) to their closest soul-siblings across world cultures (*Furusato*, *Hiraeth*, *Heimat*, *Saudade*, *Mono no aware*, *Ganbaru*, *Ubuntu*, *Philoxenia*, *Karam*, *Jeong*, *Hygge*, *Fika*, *Sobremesa*, and more) using [`data/cultural_bridges.json`](data/cultural_bridges.json).
   - Interactive Plotly **Radial Empathy Network** & **Global Constellation** comparing deep-teal cross-cultural resonance against outer-rim vermilion English flattening drift, with one-click CSV/JSON export.
   - **Proverb-to-Proverb Matcher:** Pairs **10 traditional Indian proverbs** (Kannada, Tamil, Hindi, Marathi, Bengali) with equivalent proverbs from **Japanese, African, Latin American, and European** traditions ([`data/proverb_bridges.json`](data/proverb_bridges.json)), contrasting mangled literal AI output against shared cross-continental wisdom.

4. **Tab 4 — High-Stakes Translation Harm Auditor (Public Utility)**
   - Interactive 3-domain safeguard tool covering **Rural Healthcare** (*ushna / body heat*, *ghabrahat / sinking heart*, *chills inside bones*, *eyes darkening*), **Agriculture & Land Records** (*Pahani / RTC*, *Khata mutation*, *Kharif / Rabi*, *Batai*, *Cheruvu Ayacut*, *Pattadar Passbook*), and **Education & Classroom Dignity** (*jīvakale*, *peṭ kāṭkar paṛhānā*, *ēṭṭuc curaikkāy*) using [`data/high_stakes_harms.json`](data/high_stakes_harms.json).
   - Includes a **1-click “Copy Safe Context Prompt”** box, offline custom field-phrase prompt builder, risk-reduction chart, and downloadable **Practitioner Safeguard Prompt Pack (Markdown & CSV)**.

5. **Tab 5 — Preserve a Word From Your Culture (Open Community Archive)**
   - Participatory keepsake generator inviting visitors from any culture worldwide to submit a word from their family's language.
   - Runs instant offline Tokenization Tax + Cultural Context Anchor preview, exports downloadable **SVG**, printable **HTML**, and **Markdown** Cultural Preservation Cards, and provides a pre-filled **Submit to Open Community Dataset (via GitHub)** Issue button (zero backend database needed).

6. **Tab 6 — Fix Your Own AI (Free Open-Source Cultural Guardrail Kit)**
   - MIT-licensed public-good builder kit (*“Free forever for educators, rural clinics, and open-source builders”*).
   - Dynamically generates a tailored **System Prompt Guardrail (`.md`)**, zero-dependency **Python `cultural_anchor()` helper (`.py`)**, **RAG/Eval JSON Cultural Glossary (`.json`)**, and an all-in-one **`.zip` bundle** with `LICENSE`.

7. **Tab 7 — Kinship & Respect Nuance Inspector, Cross-Lingual Atlas & 2025–2026 Research Context**
   - Interactive **Kinship & Respect Nuance Inspector** ([`data/kinship_nuances.json`](data/kinship_nuances.json)) covering *Anna, Akka, Bhaiya, Didi, Aji/Ajji, Mama, Chacha, Masi/Mausi, Chikkappa/Chithappa,* and *Chechi* — comparing Western embedding collapse (`"brother / sister / uncle"`) vs. Cultural Anchor restoration with table, Plotly drift bar chart, and CSV/JSON export.
   - Interactive **2D PCA Vector Space Map** (`scikit-learn`) of all 9 Indian languages vs. English literal anchors.
   - **9-Language × 5-Category Drift Heatmap** (*Kinship & Honorifics*, *Philosophy*, **Ecological & Seasonal Wisdom** — *Mungaru, Sawan, Vasudhaiva Kutumbakam, Panchamahabhuta, Thinai, Tholakari, Kalboishakhi, Edavappathi, Vavani, Harhi-Sauni* — *Everyday Idioms*, and *Literal Controls*).
   - Research positioning alongside **BharatBBQ (2025)**, **AI4Bharat Indic-Bias (2025)**, **MILU (NAACL 2025)**, **Indic-QA Benchmark (NAACL 2025)**, and **mmBERT (Sept 2025)**.

8. **Tab 8 — Formal Math, Transparency & 1-Click Export**
   - `st.latex` definitions for Cosine Similarity, Three-Way Triangle Drift, Angular Shift, Multi-Hop Decay Rate, Token Fertility Ratio, and Anchor Repair Gain.
   - Reproducibility note + one-click **CSV / JSON Audit Report** exports and **BibTeX** citation.

---

## Quick Start (Ultra-Lightweight, Zero PyTorch)

```bash
git clone https://github.com/hawkinggradia-commits/cultural-blind-spots.git
cd cultural-blind-spots
pip install -r requirements.txt
streamlit run app.py
```

Both `app.py` and `streamlit_app.py` are supported identically and boot in under 2 seconds using `data/indic_cultural_benchmarks.json`.

---

## Free “Awake Forever” Automation ($0 Cost)

[`.github/workflows/keep_alive_forever.yml`](.github/workflows/keep_alive_forever.yml) runs every 5 hours (`cron: "0 */5 * * *"`) plus one-click `workflow_dispatch`:
- Uses headless **Playwright Chromium** (installed **only** inside the GitHub Actions runner — never in `requirements.txt`) via [`scripts/wake_app.py`](scripts/wake_app.py).
- Detects and clicks Streamlit's wake-up button if hibernating, waits for `[data-testid="stAppViewContainer"]`, and scrolls gently for 8 seconds to reset the sleep timer.
- Runs an automatic **anti-60-day heartbeat commit** on the 1st and 15th of every month (UTC) into `logs/keep_alive_heartbeat.txt` with `[skip ci]` so GitHub never disables the cron schedule.

---

## Citation

```bibtex
@misc{hadimani2026culturalblindspots,
  title  = {Cultural Blind Spots: Quantifying Cross-Lingual Semantic Drift and Tokenization Bias in Indian Language AI Embeddings},
  author = {Hadimani, Somesh Santosh},
  year   = {2026},
  url    = {https://github.com/hawkinggradia-commits/cultural-blind-spots},
  note   = {Live interactive research lab: https://cultural-blind09-spots.streamlit.app}
}
```

## License

MIT License — see [LICENSE](LICENSE).
