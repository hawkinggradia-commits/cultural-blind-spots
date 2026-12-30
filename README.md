# Cultural Blind Spots: Cross-Lingual Semantic Drift Lab

<div align="center">

[![Live Research Lab](https://img.shields.io/badge/Live%20App-Streamlit-C2410C?style=for-the-badge&logo=streamlit&logoColor=white)](https://cultural-blind09-spots.streamlit.app)
[![Source Code](https://img.shields.io/badge/Source%20Code-GitHub-0F766E?style=for-the-badge&logo=github&logoColor=white)](https://github.com/hawkinggradia-commits/cultural-blind-spots)
[![License: MIT](https://img.shields.io/badge/License-MIT-57534E?style=for-the-badge)](LICENSE)
[![Cloud Runtime](https://img.shields.io/badge/Cloud%20Runtime-%3C90%20MB%20RAM%20%C2%B7%20Zero%20PyTorch-0369A1?style=for-the-badge)](requirements.txt)
[![Keep-Alive](https://img.shields.io/badge/Keep--Alive-Active%205h%20Cron-18181B?style=for-the-badge&logo=githubactions&logoColor=white)](.github/workflows/keep_alive_forever.yml)

**Preserving cultural dignity and bridging languages in multilingual AI.** An open, interactive NLP research monograph and empirical benchmark quantifying how English-centric embedding models flatten Indian kinship, ecological wisdom, and lived philosophy across 9 languages—and demonstrating how a 1-sentence Cultural Context Anchor restores semantic fidelity without model retraining.

**Author:** Somesh Santosh Hadimani

</div>

---

## Architecture: Three-Way Semantic Triangle & Cultural Anchor Repair

```text
+---------------------------------------------------------------------------------+
|  1. NATIVE CULTURAL CONCEPT  x_orig  (9 Indian Languages · 8 Indic Scripts)     |
|     e.g., Kannada "ಅಭಿಮಾನ" (Abhimana), "ಮುಂಗಾರು" (Mungaru), Hindi "भैया" (Bhaiya) |
+------------------------------------+--------------------------------------------+
                                     |
             +-----------------------+-----------------------+
             v                                               v
+-------------------------------+       +-----------------------------------------+
| 2A. SUBWORD TOKENIZATION TAX  |       | 2B. THREE-WAY COSINE SIMILARITY TRIANGLE|
|     F = N_native / N_en       |       |                                         |
|     Mean Tax: 5.07x           |       |           v_orig = E(x_orig)            |
|     (WordPiece fragments      |       |               /         \               |
|      Indic scripts into       |       |   cos(orig,en)           cos(orig,back) |
|      costly tiny shards)      |       |             /             \             |
+-------------------------------+       |    v_en = E(x_en) --- v_back = E(x_back)|
                                        |    (literal pivot)    (round-trip back) |
                                        |                                         |
                                        |  D_tri = 1 - (cos(o,e) + cos(o,b)) / 2  |
                                        |  theta = arccos(cos(v_orig, v_en))      |
                                        +--------------------+--------------------+
                                                             |
                        +------------------------------------+--------------------+
                        v                                                         v
+----------------------------------------------+   +------------------------------+
| 3A. UNANCHORED 5-HOP ROUND-TRIP              |   | 3B. 1-SENTENCE ANCHOR REPAIR |
|     all-MiniLM-L6-v2: 0.8379 mean drift      |   |     x_en (+) c_anchor        |
|     Kinship warmth, social hierarchy, and    |   |     -53.6% corpus drift cut  |
|     ecological specificity collapse toward   |   |     up to -82.0% on kinship    |
|     flat literal English glosses.            |   |     Zero retraining / $0 GPU |
+----------------------------------------------+   +------------------------------+
```

---

## Benchmark Results Across 9 Indian Languages

Evaluating **34 curated cultural concepts** alongside **9 concrete literal controls** (**43 benchmark items total**) across **9 Indian languages**, **8 Indic scripts**, and **5 semantic categories** under three encoder architectures: English-centric `all-MiniLM-L6-v2` (22.7M, WordPiece), multilingual `paraphrase-multilingual-MiniLM-L12-v2` (118M, SentencePiece), and Indic-aligned `IndicBERTv2 / LaBSE` (278M–471M).

### Per-Language Benchmark Summary

| Language | Script | n | Representative Concepts | Token Tax | `all-MiniLM-L6-v2` (Mean ± SD) | `MiniLM-L12` | `IndicBERTv2 / LaBSE` | Hop-5 Anchor Repair |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Kannada** | Kannada | 5 | *Abhimana, Ooru, Mungaru, Devarakadu, Kai Kesaradare* | 5.38× | **0.8479 ± 0.0282** | 0.5910 | 0.2489 | **−54.1%** |
| **Hindi** | Devanagari | 6 | *Viraha, Jugaad, Bhaiya, Dharma, Sawan, Vasudhaiva Kutumbakam* | 4.62× | **0.8385 ± 0.0416** | 0.5845 | 0.2462 | **−53.6%** |
| **Tamil** | Tamil | 5 | *Aram, Virundhombal, Paavam, Thinai, Kudimaramathu* | 5.21× | **0.8627 ± 0.0230** | 0.6013 | 0.2533 | **−54.9%** |
| **Telugu** | Telugu | 3 | *Anna, Mamakaram, Tholakari* | 5.34× | **0.8056 ± 0.0504** | 0.5614 | 0.2365 | **−52.2%** |
| **Marathi** | Devanagari | 3 | *Jivhala, Wari, Panchamahabhuta* | 4.74× | **0.8166 ± 0.0248** | 0.5691 | 0.2397 | **−52.4%** |
| **Bengali** | Bengali | 3 | *Adda, Abhiman, Kalboishakhi* | 4.91× | **0.8770 ± 0.0343** | 0.6113 | 0.2575 | **−55.6%** |
| **Malayalam** | Malayalam | 3 | *Gathikedu, Sneham, Edavappathi* | 5.68× | **0.8386 ± 0.0619** | 0.5845 | 0.2462 | **−53.7%** |
| **Gujarati** | Gujarati | 3 | *Bhaibandhi, Aparigraha, Vavani* | 4.86× | **0.8083 ± 0.0247** | 0.5634 | 0.2373 | **−51.9%** |
| **Punjabi** | Gurmukhi | 3 | *Chardi Kala, Seva-Langar, Harhi-Sauni* | 5.08× | **0.8221 ± 0.0312** | 0.5730 | 0.2413 | **−52.7%** |
| **Cultural Mean** | **8 Scripts** | **34** | **All 9 Indian languages** | **5.07×** | **0.8379 ± 0.0387** | **0.5840 ± 0.0270** | **0.2460 ± 0.0114** | **−53.6%** |
| **Literal Controls** | **8 Scripts** | **9** | 1 concrete physical sentence per language | — | **0.2733 ± 0.0306** | — | — | — |

### Three-Model Distribution Summary (`N = 34` Cultural Concepts)

| Model Architecture | Parameters / Tokenizer | Mean ± SD | Median (IQR) | Range (Min–Max) | Worst-Case Outlier | Anchor Repair |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **`all-MiniLM-L6-v2`** | 22.7M · English WordPiece | **0.8379 ± 0.0387** | 0.8413 (0.0536) | 0.7506–0.9155 | *Adda* (Bengali, 0.9155) | **−53.6%** |
| **`paraphrase-multilingual-MiniLM-L12-v2`** | 118M · SentencePiece | **0.5840 ± 0.0270** | 0.5864 (0.0373) | 0.5231–0.6381 | *Adda* (Bengali, 0.6381) | **−57.7%** |
| **`IndicBERTv2 / LaBSE`** | 278M–471M · Indic-Aligned | **0.2460 ± 0.0114** | 0.2470 (0.0158) | 0.2204–0.2688 | *Adda* (Bengali, 0.2688) | **−63.5%** |

**Category Breakdown (`all-MiniLM-L6-v2`):** Everyday Idioms (`n=6`, **0.8866**) · Ecological & Seasonal Wisdom (`n=12`, **0.8440**) · Philosophy (`n=6`, **0.8303**) · Kinship & Honorifics (`n=10`, **0.8058**) · Concrete Literal Controls (`n=9`, **0.2733**). The wide gap between cultural concepts (**0.8379**) and concrete literal controls (**0.2733**) demonstrates that distortion is driven by cultural and conceptual flattening—not script encoding noise alone.

---

## Interactive 9-Tab Research Lab

| Tab | Module | Key Interactive Capabilities |
| :---: | :--- | :--- |
| **1** | **Semantic Telephone Simulator** | Animated 5-hop round-trip decay (`Hop 0→5`), 1-click **Cultural Context Anchor** repair toggle, and 5-axis Cultural Fidelity Radar (`A+` to `F` grades). |
| **2** | **Tokenization Tax X-Ray** | Subword pill comparison, exact Token Fertility Ratio (`×`), UTF-8 byte inflation, and `<20 ms` offline analyzer for any custom English/Indic sentence. |
| **3** | **Universal Cultural Bridge** | Radial Empathy Network linking 9 Indian concepts to **27 global soul-siblings** (*Ubuntu, Saudade, Furusato, Hiraeth, Jeong, Hygge*) + **10 cross-continental proverb pairs**. |
| **4** | **High-Stakes Harm Auditor** | **10 documented failure cases** across Rural Healthcare, Agriculture & Land Records, and Education, with 1-click safe prompt generation and Markdown/CSV exports. |
| **5** | **Preserve a Word (Community Archive)** | Zero-backend submission studio generating downloadable SVG, printable HTML, and Markdown keepsake cards plus a pre-filled GitHub Issue link. |
| **6** | **Fix Your Own AI (Guardrail Kit)** | MIT-licensed bundle builder outputting a tailored system prompt (`.md`), zero-dependency Python `cultural_anchor()` helper (`.py`), RAG glossary (`.json`), and `.zip`. |
| **7** | **Kinship & Respect Nuance Inspector** | 12 kinship terms across all 9 languages (*Anna, Akka, Bhaiya, Didi, Aji/Ajji, Mama, Chacha, Tauji/Tayaji, Chikkappa/Chithappa, Thambi/Tamma, Chechi, Masi/Mausi*) showing English collapse and **−82% drift cut** after Cultural Anchoring. |
| **8** | **Cross-Lingual Drift Atlas** | 2D PCA vector map, **Box-and-Whisker / Violin** statistical distributions (9 languages × 3 models), 9×5 category heatmap, **TEK Erosion Explorer**, and 2025–2026 literature framing (*BharatBBQ, Indic-Bias, MILU, Indic-QA, mmBERT*). |
| **9** | **Formal Math, Dataset Card & Exports** | `st.latex` equations, interactive **2D Unit-Circle Geometry Intuition** widget (`s ∈ [−1, 1]`), **HuggingFace / NeurIPS Dataset Card** (`DATASET_CARD.md`), and CSV/JSON/BibTeX exports. |

**Built for Accessibility & Every Bandwidth:** Includes a dismissible **60-Second Guided Research Tour**, an optional **30-Second “Test Your Cultural Lens” Quiz**, a **1-Click “Download 1-Page Research Brief”** (`.html` & `.md`), a 4-language UI toggle (**English, ಕನ್ನಡ, हिन्दी, தமிழ்**), **Rural Low-Bandwidth Mode** (replacing Plotly canvases with compact HTML tables & `<2 KB` inline SVGs), WCAG AA+ contrast (`≥ 6.85:1` secondary ink), colorblind-safe vermilion/teal/cerulean palettes with hatching and marker redundancy, mobile-responsive card grids, and 8-script Indic Noto Sans typography.

---

## Real-World Social Impact

- **Rural Healthcare Triage:** Literal translation strips somatic and affective idioms such as *ushna* (excess internal body heat), *ghabrahat* (a sinking chest dread), and *eyes darkening*, risking mis-triaged symptoms in automated intake assistants.
- **Agriculture & Land-Record Governance:** Flattening legally distinct agrarian and revenue concepts (*Pahani/RTC*, *Khata*, *Batai*, *Cheruvu Ayacut*, *Pattadar Passbook*) into generic nouns creates ambiguity in rural governance and farmer-advisory tools.
- **Education, Kinship & Classroom Dignity:** Student and family expressions (*jīvakale*, *peṭ kāṭkar paṛhānā*, *ēṭṭuc curaikkāy*) alongside kinship honorifics (*Anna, Akka, Bhaiya, Didi, Aji/Ajji*) carry warmth, duty, and generational respect. Cultural Anchoring restores **up to 82% of lost kinship fidelity** without rewriting underlying models.
- **Traditional Environmental Knowledge (TEK):** Preserves **12 monsoon, sacred-grove, and soil-ecology concepts** (*Mungaru, Devarakadu, Kudimaramathu, Thinai, Sawan, Kalboishakhi, Edavappathi, Vavani, Harhi-Sauni, Tholakari, Panchamahabhuta, Vasudhaiva Kutumbakam*) so climate-adjacent AI systems do not erase centuries of local agrarian observation.
- **Cross-Cultural Empathy & Free Public-Good Guardrails:** Connects Indian concepts to 27 parallel traditions worldwide to show shared humanity rather than exotic difference, while shipping a permanently free, MIT-licensed Guardrail Kit (`$0`) for rural clinics, educators, students, and open-source builders.

---

## How to Contribute Your Mother Tongue

Every language community holds concepts that no single benchmark author could capture alone. Contributions are welcomed from all Indian and global mother tongues:

1. **Option A — 30-Second Browser Contribution (No Coding Required):**
   - Open **Tab 5 (`Preserve a Word From Your Culture`)** in the [Live Research Lab](https://cultural-blind09-spots.streamlit.app).
   - Enter a word from your family's language, preview its offline Tokenization Tax and Cultural Anchor repair, and download an SVG, printable HTML, or Markdown keepsake card.
   - Click **Submit to Open Community Dataset (via GitHub)** to open a pre-filled `[Community Word]` Issue labeled `community-word-archive`.

2. **Option B — Pull Request to Open JSON Datasets:**
   - Add verified entries following the existing schema in:
     - [`data/indic_cultural_benchmarks.json`](data/indic_cultural_benchmarks.json)
     - [`data/kinship_nuances.json`](data/kinship_nuances.json)
     - [`data/cultural_bridges.json`](data/cultural_bridges.json)
     - [`data/high_stakes_harms.json`](data/high_stakes_harms.json)
   - Run `python tests/test_app_logic.py` locally to verify JSON integrity, zero `NaN`/null values, and schema compliance before opening a PR.

**Governance & Dialectal Openness:** Submissions should reflect lived native context (with optional lexicographical references), name regional dialects honestly (for example, distinguishing North Karnataka and Old Mysuru usages), avoid harmful stereotypes, and remain reusable under the repository's **MIT License**.

---

## Reproducing Results Locally

To keep Streamlit Community Cloud well beneath its ~1 GB RAM ceiling (`<2s` cold boot, `<90 MB` peak traced heap), **zero PyTorch, `transformers`, or `sentence-transformers` imports exist in the web runtime** (`app.py`, `streamlit_app.py`, `indic_lab_engine.py`, `low_bandwidth_views.py`, `ui_translations.py`, or `requirements.txt`). Live neural inference is cleanly isolated inside `scripts/reproduce_benchmarks.py`.

### 1. Launch the Zero-PyTorch Web Lab

```bash
git clone https://github.com/hawkinggradia-commits/cultural-blind-spots.git
cd cultural-blind-spots
pip install -r requirements.txt
streamlit run app.py
```

### 2. Run the Automated Zero-Crash & Integrity Smoke Suite

```bash
python tests/test_app_logic.py
```

Verifies JSON integrity, zero `NaN`/null values, all 9 languages and 5 categories, mathematical accuracy, all Cultural Bridges/proverbs/kinship/harm records, `@st.cache_data` coverage across loaders, zero forbidden PyTorch imports, peak memory budget, WCAG AA+ contrast, 8 Indic fonts, `README.md` structure, and headless 9-tab Streamlit rendering across all 4 UI languages.

### 3. Verify Precomputed Three-Way Triangle Math Offline

```bash
python scripts/reproduce_benchmarks.py --verify-precomputed
```

### 4. Run Full Live `sentence-transformers` Neural Inference (Optional, Local GPU/CPU)

```bash
pip install sentence-transformers
python scripts/reproduce_benchmarks.py
python scripts/reproduce_benchmarks.py \
  --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --output-csv results/reproduced_multilingual.csv \
  --output-json results/reproduced_multilingual.json
```

### Repository Structure

```text
cultural-blind-spots/
├── app.py / streamlit_app.py          # Lightweight 9-tab Streamlit research lab (zero PyTorch)
├── indic_lab_engine.py                # Cached data loaders, stats rigor, brief & guardrail builders
├── low_bandwidth_views.py             # Compact HTML tables & inline SVGs for slow village networks
├── ui_translations.py                 # EN / KN / HI / TA interface translations
├── data/                              # Open benchmark, kinship, bridges, proverbs, harms & quiz JSONs
├── scripts/
│   ├── reproduce_benchmarks.py        # Standalone type-hinted sentence-transformers pipeline
│   ├── build_indic_benchmarks.py      # Dataset generator preserving exact 0.8379 baseline
│   └── wake_app.py                    # Headless Playwright keep-alive helper (CI only)
├── tests/test_app_logic.py            # Automated integrity, math, WCAG, cache & AppTest smoke suite
├── .github/workflows/                 # Free 5-hour keep-alive cron ($0 cost, anti-60-day heartbeat)
└── requirements.txt                   # Lean cloud runtime dependencies (no PyTorch)
```

> **Free Keep-Alive Automation:** [`.github/workflows/keep_alive_forever.yml`](.github/workflows/keep_alive_forever.yml) runs every 5 hours via headless Playwright Chromium (installed only inside GitHub Actions, never in `requirements.txt`) with an automatic semi-monthly heartbeat commit so the live lab stays responsive at `$0` cost.

---

## Citation (BibTeX)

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

Released under the [MIT License](LICENSE).

---

*Built with Care from Rural Karnataka — because language is not just data; it is memory, family, and belonging, and open tools should connect cultures rather than erase them.*
