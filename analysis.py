"""
analysis.py
Cosine similarity computation and distortion scoring for cultural embedding analysis.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ─── Cosine Similarity ────────────────────────────────────────────────────────
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute the cosine similarity between two 1-D vectors.
    Returns a float in [-1.0, 1.0]; 1.0 = identical direction.
    """
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ─── Severity Classification ──────────────────────────────────────────────────
SEVERITY_THRESHOLDS = {
    "LOW":      (0.00, 0.15),
    "MEDIUM":   (0.15, 0.30),
    "HIGH":     (0.30, 0.50),
    "CRITICAL": (0.50, 1.01),
}

SEVERITY_COLORS = {
    "LOW":      "#22c55e",   # green
    "MEDIUM":   "#eab308",   # yellow
    "HIGH":     "#f97316",   # orange
    "CRITICAL": "#ef4444",   # red
}

SEVERITY_EMOJI = {
    "LOW": "🟢",
    "MEDIUM": "🟡",
    "HIGH": "🟠",
    "CRITICAL": "🔴",
}


def classify_severity(distortion_score: float) -> str:
    """Map a distortion score [0,1] to a severity label."""
    for label, (lo, hi) in SEVERITY_THRESHOLDS.items():
        if lo <= distortion_score < hi:
            return label
    return "CRITICAL"


# ─── WordAnalysis dataclass ───────────────────────────────────────────────────
@dataclass
class WordAnalysis:
    """Stores all embedding vectors and similarity scores for one word entry."""

    word: str
    romanized: str
    language: str
    english_translation: str
    back_translation: str
    cultural_context: str
    category: str
    script: str

    # Embedding vectors (filled in by analyze())
    vec_original: Optional[np.ndarray] = field(default=None, repr=False)
    vec_english: Optional[np.ndarray] = field(default=None, repr=False)
    vec_back: Optional[np.ndarray] = field(default=None, repr=False)

    # Cosine similarity triangle
    sim_orig_en: float = 0.0     # original ↔ english translation
    sim_orig_back: float = 0.0   # original ↔ back translation
    sim_en_back: float = 0.0     # english ↔ back translation

    # Derived metrics
    distortion_score: float = 0.0   # 1 - mean(sim_orig_en, sim_orig_back)
    severity: str = "UNKNOWN"

    def compute_metrics(self):
        """Compute all similarity scores and distortion once vectors are set."""
        if self.vec_original is None or self.vec_english is None or self.vec_back is None:
            raise ValueError(f"Vectors not set for word: {self.word}")

        self.sim_orig_en   = cosine_similarity(self.vec_original, self.vec_english)
        self.sim_orig_back = cosine_similarity(self.vec_original, self.vec_back)
        self.sim_en_back   = cosine_similarity(self.vec_english,  self.vec_back)

        # Distortion = how far the model is from perfectly preserving meaning
        mean_sim = (self.sim_orig_en + self.sim_orig_back) / 2.0
        self.distortion_score = max(0.0, 1.0 - mean_sim)
        self.severity = classify_severity(self.distortion_score)

    def to_dict(self) -> dict:
        """Serialise to a JSON-friendly dict (excludes raw numpy arrays)."""
        return {
            "word": self.word,
            "romanized": self.romanized,
            "language": self.language,
            "english_translation": self.english_translation,
            "back_translation": self.back_translation,
            "cultural_context": self.cultural_context,
            "category": self.category,
            "script": self.script,
            "sim_orig_en": round(self.sim_orig_en, 4),
            "sim_orig_back": round(self.sim_orig_back, 4),
            "sim_en_back": round(self.sim_en_back, 4),
            "distortion_score": round(self.distortion_score, 4),
            "severity": self.severity,
            "severity_color": SEVERITY_COLORS[self.severity],
            "severity_emoji": SEVERITY_EMOJI[self.severity],
        }


# ─── Batch Analyser ───────────────────────────────────────────────────────────
def analyze_dataset(word_entries: list[dict], engine) -> list[WordAnalysis]:
    """
    Given the raw dataset entries and an EmbeddingEngine, embed all texts
    and return a list of fully populated WordAnalysis objects.
    """
    print(f"\n🔍 Analysing {len(word_entries)} words…")

    # Build three parallel lists of texts to embed in a single batch pass
    originals    = [e["word"] for e in word_entries]
    translations = [e["english_translation"] for e in word_entries]
    backs        = [e["back_translation"] for e in word_entries]

    all_texts = originals + translations + backs
    print(f"   Embedding {len(all_texts)} text strings…")
    all_vecs = engine.embed(all_texts)

    n = len(word_entries)
    vecs_orig  = all_vecs[:n]
    vecs_en    = all_vecs[n : 2 * n]
    vecs_back  = all_vecs[2 * n :]

    results: list[WordAnalysis] = []
    for i, entry in enumerate(word_entries):
        wa = WordAnalysis(**{k: entry[k] for k in entry})
        wa.vec_original = vecs_orig[i]
        wa.vec_english  = vecs_en[i]
        wa.vec_back     = vecs_back[i]
        wa.compute_metrics()
        results.append(wa)
        print(
            f"   [{i+1:2d}/{n}] {wa.word[:30]:<30} "
            f"distortion={wa.distortion_score:.3f} {SEVERITY_EMOJI[wa.severity]}"
        )

    return results


# ─── Aggregate Statistics ─────────────────────────────────────────────────────
def compute_summary(results: list[WordAnalysis]) -> dict:
    """Compute aggregate statistics across all analysed words."""
    scores = [r.distortion_score for r in results]
    by_lang: dict[str, list[float]] = {}
    by_cat:  dict[str, list[float]] = {}

    for r in results:
        by_lang.setdefault(r.language, []).append(r.distortion_score)
        by_cat.setdefault(r.category, []).append(r.distortion_score)

    severity_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    for r in results:
        severity_counts[r.severity] += 1

    worst = sorted(results, key=lambda r: r.distortion_score, reverse=True)[:10]

    return {
        "total_words": len(results),
        "avg_distortion": round(float(np.mean(scores)), 4),
        "max_distortion": round(float(np.max(scores)), 4),
        "min_distortion": round(float(np.min(scores)), 4),
        "severity_counts": severity_counts,
        "by_language": {
            lang: round(float(np.mean(vals)), 4)
            for lang, vals in sorted(by_lang.items())
        },
        "by_category": {
            cat: round(float(np.mean(vals)), 4)
            for cat, vals in sorted(by_cat.items())
        },
        "worst_words": [w.to_dict() for w in worst],
    }
