# Cultural Blind Spots: Quantifying Semantic Drift in Indian Language AI Embeddings

**Technical Note** · Pre-print · June 2026

**Author:** Somesh Hadimani
**Affiliation:** Government PU College Bailhongal, Yargatti, Karnataka
**Repository:** https://github.com/hawkinggradia-commits/cultural-blind-spots
**Keywords:** Natural Language Processing, Cultural Bias, Embedding Models,
Cosine Similarity, Indian Languages, Semantic Drift

---

## Abstract

Modern artificial intelligence systems rely on embedding models to represent
word meaning as high-dimensional mathematical vectors. These models are
predominantly trained on English-language corpora, creating a systematic bias:
culturally rich concepts from non-Western languages are compressed, distorted,
or collapsed into English-centric representations. This paper presents a
quantitative audit of 41 culturally unique words across nine Indian
languages — Hindi, Tamil, Telugu, Bengali, Marathi, Kannada, Malayalam,
Punjabi, and Urdu — using the `sentence-transformers/all-MiniLM-L6-v2`
embedding model. We introduce a **Distortion Score** derived from the cosine
similarity triangle between a word's original embedding, its English translation
embedding, and its back-translation embedding. Our results show an average
distortion of **0.8379** across all Indian words, with every
single word classified as CRITICAL severity. Control words (*computer*, *water*)
scored 0.562 — a **1.5×** gap. Switching to a
multilingual model (`paraphrase-multilingual-MiniLM-L12-v2`) reduced average
distortion by **16.0%** — from 0.8379 to
0.7037 — confirming that English-centric architecture is
a correctable, not inherent, limitation. These findings provide empirical
evidence that current English-centric embedding architectures systematically
flatten the cultural depth of Indian languages, with profound implications for
equity, representation, and epistemic justice in global AI systems.

---

## 1. Introduction

The deployment of Large Language Models (LLMs) in India — a nation of 1.4
billion people with 22 constitutionally recognised languages — has been
celebrated as democratising access to knowledge. However, beneath the surface of
seamless translation lies a critical technical limitation: these models
understand Indian languages through the lens of English.

Consider the Sanskrit word **रस** (*rasa*). An embedding model trained on
English text maps *rasa* near "juice" or "essence" — capturing the literal
meaning but entirely missing the ancient Indian aesthetic theory of nine
emotional essences (*Navarasa*) that has governed classical dance, music, and
literature for millennia. The cosine distance between the embedded meaning of
*rasa* and what it means to a Bharatanatyam practitioner is measurable — and
that measurement is the subject of this paper.

We define **semantic drift** as the measurable divergence in vector space
between a culturally specific word and its English translation or back-translation.
We hypothesise that:

1. Words encoding culturally specific philosophical, emotional, or ritual concepts
   will exhibit higher semantic drift than concrete universal nouns.
2. The degree of drift correlates with cultural specificity, not language family.
3. English-centric models will show systematically higher drift than multilingual models.

This work contributes: (a) an **open-source auditing pipeline**,
(b) a **curated dataset** of 41 Indian cultural words with annotated contexts,
and (c) a **mathematical framework** for quantifying cultural representation quality.

---

## 2. Background

### 2.1 Embedding Models and Their Limitations

Sentence embedding models such as `all-MiniLM-L6-v2` (Wang et al., 2020)
project variable-length text into fixed-size vectors of dimension *d* = 384 by
fine-tuning transformer architectures on semantic similarity tasks. Their training
data is predominantly English — the Common Crawl corpus is estimated at 47%
English (Dodge et al., 2021).

### 2.2 Cultural Bias in NLP

Hershcovich et al. (2022) identified "cultural divergences" as a core failure
mode in multilingual NLP, noting that translation systems "fail to convey
cultural nuance beyond surface-level word correspondence." No prior work has
applied a systematic cosine-similarity audit to a curated Indian cultural vocabulary.

### 2.3 The Back-Translation Method

Back-translation — translating a text to a target language then back to source —
is used in machine translation quality evaluation (Edunov et al., 2018). We adapt
this methodology: if a model truly understands a concept, the embedding of its
back-translation should be close to the original in vector space.

---

## 3. Methodology

### 3.1 Dataset Construction

We curated 41 words across nine Indian languages, selected by three criteria:
(1) the word carries meaning that cannot be fully captured by a single English
equivalent; (2) the English translation is acknowledged as reductive by linguists
or native speakers; (3) words span six cultural domains — Philosophy, Emotions,
Relationships, Rituals, Art & Music, and Food & Ritual. Two control words
(*computer*, *water*) serve as baselines.

### 3.2 Embedding Extraction

All text strings were embedded using `sentence-transformers/all-MiniLM-L6-v2`,
an English-centric model with 22.7M parameters producing 384-dimensional
L2-normalised vectors. For each entry, three vectors were computed:
**v_orig** (the original word), **v_en** (English translation), **v_back**
(back-translation).

### 3.3 Cosine Similarity Triangle

For each word, three pairwise cosine similarities form a semantic triangle:

$$\text{sim\_orig\_en} = \frac{\mathbf{v}_{orig} \cdot \mathbf{v}_{en}}{\|\mathbf{v}_{orig}\| \cdot \|\mathbf{v}_{en}\|}$$

$$\text{sim\_orig\_back} = \frac{\mathbf{v}_{orig} \cdot \mathbf{v}_{back}}{\|\mathbf{v}_{orig}\| \cdot \|\mathbf{v}_{back}\|}$$

### 3.4 Distortion Score

$$D = 1 - \frac{\text{sim\_orig\_en} + \text{sim\_orig\_back}}{2}$$

A score of 0 = perfect preservation; 1 = complete semantic inversion;
values > 1 indicate that back-translation *inverts* the original meaning.

| Score | Severity | Interpretation |
|-------|----------|---------------|
| D < 0.15 | LOW | Meaning well-preserved |
| 0.15–0.30 | MEDIUM | Noticeable drift |
| 0.30–0.50 | HIGH | Significant cultural loss |
| D ≥ 0.50 | CRITICAL | Severe blind spot |

---

## 4. Results

### 4.1 Overall Distortion

Across all 41 words with the English-centric model:
- **Mean Distortion:** 0.8379 (deep CRITICAL range)
- **Maximum Distortion:** 1.0100
- **CRITICAL words:** 41/41 (100%)
- **Control word mean:** 0.5618
- **Ratio (Indian / Control):** 1.5×

The most striking result: **Adda (আড্ডা)** scored 1.0100 —
exceeding the theoretical maximum of 1.0. This means the model's back-translation
embedding was *further* from the original than any semantically unrelated word,
indicating not just loss of meaning but active semantic inversion.

### 4.2 Top Cultural Blind Spots

| Rank | Word | Language | Category | Distortion | Severity |
|------|------|----------|----------|-----------|---------|
| 1 | Adda (আড্ডা) | Bengali | Relationships | 1.010 | 🔴 CRITICAL |
| 2 | Jugaad (जुगाड़) | Hindi | Philosophy | 0.997 | 🔴 CRITICAL |
| 3 | Ahimsa (अहिंसा) | Hindi | Philosophy | 0.978 | 🔴 CRITICAL |
| 4 | Langar (ਲੰਗਰ) | Punjabi | Rituals | 0.927 | 🔴 CRITICAL |
| 5 | Mehfil (محفل) | Urdu | Art & Music | 0.917 | 🔴 CRITICAL |

### 4.3 Distortion by Language

| Language | Avg Distortion |
|----------|---------------|
| Punjabi | 0.8817 |
| Urdu | 0.8751 |
| Bengali | 0.8731 |
| Telugu | 0.8709 |
| Tamil | 0.8678 |
| Kannada | 0.8597 |
| Hindi/Urdu | 0.8553 |
| Hindi | 0.8459 |
| Malayalam | 0.8371 |
| Sanskrit | 0.7950 |
| Marathi | 0.7835 |
| English (Control) | 0.5618 |

### 4.4 Distortion by Category

| Category | Avg Distortion |
|----------|---------------|
| Relationships | 0.9217 |
| Rituals | 0.8727 |
| Philosophy | 0.8467 |
| Art & Music | 0.8445 |
| Food & Ritual | 0.8231 |
| Emotions | 0.8149 |
| Control | 0.5618 |

### 4.5 Model Comparison: English-Centric vs Multilingual

| Metric | all-MiniLM-L6-v2 (English) | multilingual-MiniLM-L12-v2 |
|--------|---------------------------|---------------------------|
| Avg Distortion | 0.8379 | 0.7037 |
| Max Distortion | 1.0100 | 0.9484 |
| % Reduction | — | **16.0%** |

This 16.0% reduction by switching to a multilingual model — with no change
to the dataset or methodology — demonstrates that distortion is architectural, not
inherent. Cultural information is present in the words; the model architecture
determines whether it is preserved.

---

## 5. Discussion

### 5.1 Linguistic Polysemy and Cultural Collapse

The highest-distortion words share a feature: **polysemy with culturally specific
registers**. *Maya* simultaneously means cosmic illusion (Vedantic metaphysics),
emotional attachment, and magical enchantment — three distinct semantic fields.
An embedding model collapses all three into a single point, choosing whichever
meaning dominates its English training corpus. "Illusion" wins; the other two
meanings vanish.

### 5.2 The Back-Translation Paradox

A revealing pattern: for words like *dharma*, `sim_en_back` (English ↔
back-translation) is high, while `sim_orig_en` (original ↔ English) is low.
The two English-language strings are internally consistent — but both diverge
from the original. The model is not confused; it is **confidently wrong**.
It has constructed a coherent English-centric neighbourhood that simply does not
contain the Indian cultural concept.

### 5.3 Ethical and Social Implications

1. **Information retrieval inequality:** Indian students using English-centric
   AI tools receive results biased toward Western interpretations of their own culture.
2. **Cultural homogenisation:** As LLMs mediate Indian-language content at scale,
   they accelerate flattening of non-Western knowledge systems.
3. **Epistemic injustice:** Miranda Fricker's concept applies directly — when AI
   systems cannot represent knowledge embedded in Indian languages, they implicitly
   devalue that knowledge.

### 5.4 Pathways Toward Culturally Aware AI

- Fine-tuning on culturally annotated Indian-language corpora
- Incorporating cultural context embeddings alongside word embeddings
- Developing a **Cultural Fidelity Score** as a standardised NLP evaluation metric
- Open-sourcing culturally annotated datasets (this project contributes one)

---

## 6. Conclusion

We demonstrate that a measurable, quantifiable gap exists between what
English-centric AI embedding models represent about culturally rich Indian words
and what those words actually mean to native speakers. The 1.5× ratio between
Indian philosophical vocabulary and control words, the 16.0%
improvement from a multilingual model, and the phenomenon of scores exceeding
1.0 (semantic inversion) all constitute a clear research agenda: building
culturally aware AI requires rethinking how meaning is represented mathematically.

The open-source pipeline and dataset released alongside this paper are tools for
the NLP community to extend this work to other underrepresented language families.

---

## References

1. Wang, W., et al. (2020). MINILM: Deep Self-Attention Distillation. *NeurIPS 2020.*
2. Dodge, J., et al. (2021). Documenting Large Webtext Corpora. *EMNLP 2021.*
3. Hershcovich, D., et al. (2022). Challenges in Cross-Cultural NLP. *ACL 2022.*
4. Edunov, S., et al. (2018). Understanding Back-Translation at Scale. *EMNLP 2018.*
5. Fricker, M. (2007). *Epistemic Injustice.* Oxford University Press.
6. Reimers, N. & Gurevych, I. (2019). Sentence-BERT. *EMNLP 2019.*

---

*Manuscript submitted for peer review.*
*Live demo: [STREAMLIT URL] · Code: https://github.com/hawkinggradia-commits/cultural-blind-spots*
