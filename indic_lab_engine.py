"""
indic_lab_engine.py
Lightweight, zero-PyTorch analytics engine powering the Cross-Lingual Semantic
Drift Research Lab (Distill.pub paper edition).

Provides:
  - @st.cache_resource loader for data/indic_cultural_benchmarks.json
  - Offline pure-Python Live Tokenization Tax & Subword X-Ray analyzer (<20ms)
  - @st.cache_data PCA projection & 9x4 Language x Category drift matrix
  - Clean CSV / JSON report export payloads
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "indic_cultural_benchmarks.json"
BRIDGES_FILE = ROOT / "data" / "cultural_bridges.json"

SCRIPT_RANGES = [
    ("Kannada", 0x0C80, 0x0CFF, 5.38),
    ("Devanagari", 0x0900, 0x097F, 4.68),
    ("Tamil", 0x0B80, 0x0BFF, 5.21),
    ("Telugu", 0x0C00, 0x0C7F, 5.34),
    ("Bengali", 0x0980, 0x09FF, 4.91),
    ("Malayalam", 0x0D00, 0x0D7F, 5.68),
    ("Gujarati", 0x0A80, 0x0AFF, 4.86),
    ("Gurmukhi", 0x0A00, 0x0A7F, 5.08),
]


@st.cache_resource(show_spinner=False)
def load_benchmarks() -> dict:
    """Load precomputed 9-language cultural drift dataset once per process."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "data/indic_cultural_benchmarks.json not found. "
            "Run `python scripts/build_indic_benchmarks.py` first."
        )
    with DATA_FILE.open(encoding="utf-8") as f:
        return json.load(f)


def detect_unicode_script(text: str) -> Tuple[str, float]:
    """Detect dominant Unicode script and baseline WordPiece fertility factor."""
    counts: Dict[str, int] = {"Latin": 0}
    for name, _, _, _ in SCRIPT_RANGES:
        counts[name] = 0

    for ch in text:
        cp = ord(ch)
        matched = False
        for name, lo, hi, _ in SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[name] += 1
                matched = True
                break
        if not matched and ("a" <= ch.lower() <= "z"):
            counts["Latin"] += 1

    best_name, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    if best_cnt == 0:
        return "Mixed", 1.25
    if best_name == "Latin":
        return "Latin", 1.18
    for name, _, _, mult in SCRIPT_RANGES:
        if name == best_name:
            return name, mult
    return best_name, 4.80


def simulate_wordpiece_pills(text: str, script: str) -> List[str]:
    """
    Pure-Python subword visualizer illustrating how an English-centric WordPiece
    tokenizer preserves English whole words while shattering Indic aksharas and
    dependent vowel matras into continuation fragments (`##`).
    """
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    if not words:
        return []

    if script == "Latin":
        pills: List[str] = []
        for w in words:
            clean = w.strip(".,;:!?\"'()—-")
            if not clean:
                continue
            if len(clean) <= 8:
                pills.append(clean.lower())
            else:
                pills.append(clean[:5].lower())
                pills.append("##" + clean[5:].lower())
        return pills

    pills = []
    for w in words:
        chars = list(w)
        if not chars:
            continue
        i = 0
        first = True
        while i < len(chars):
            # Split at Indic matras/virama or every 1-2 codepoints
            cp = ord(chars[i])
            if 0x0900 <= cp <= 0x0D7F:
                chunk = chars[i]
                i += 1
            else:
                chunk = "".join(chars[i : i + 2])
                i += 2
            pills.append(chunk if first else "##" + chunk)
            first = False
    return pills


def analyze_custom_tokenization(english_text: str, indic_text: str) -> dict:
    """
    Offline subword fertility, UTF-8 byte inflation, and drift-risk heuristic.
    Executes in <15ms with zero network or GPU dependencies.
    """
    en_clean = english_text.strip() or "quiet protective affection"
    in_clean = indic_text.strip() or "ಅಭಿಮಾನ"

    en_script, _ = detect_unicode_script(en_clean)
    in_script, script_mult = detect_unicode_script(in_clean)

    en_tokens = simulate_wordpiece_pills(en_clean, en_script)
    in_tokens = simulate_wordpiece_pills(in_clean, in_script)

    en_words = max(1, len(re.findall(r"\S+", en_clean)))
    in_words = max(1, len(re.findall(r"\S+", in_clean)))

    # Blend observed fragment count with empirical WordPiece fertility priors
    en_tok_count = max(1, len(en_tokens))
    in_tok_raw = max(1, len(in_tokens))
    fertility_en = en_tok_count / en_words
    fertility_in = round(max(in_tok_raw / in_words, script_mult * (0.85 if in_script != "Latin" else 1.0)), 2)
    tax_ratio = round(fertility_in / max(fertility_en, 1.0), 2)

    en_bytes = max(1, len(en_clean.encode("utf-8")))
    in_bytes = max(1, len(in_clean.encode("utf-8")))
    byte_ratio = round(in_bytes / en_bytes, 2)

    # Heuristic drift risk combining script divergence, tax ratio, and length mismatch
    if in_script == "Latin":
        drift_risk = round(min(0.45, 0.14 + abs(en_words - in_words) * 0.04), 3)
    else:
        drift_risk = round(min(0.96, 0.42 + (tax_ratio - 1.0) * 0.095), 3)

    if drift_risk < 0.25:
        risk_label, risk_color = "LOW", "#0F766E"
    elif drift_risk < 0.50:
        risk_label, risk_color = "MODERATE", "#B45309"
    elif drift_risk < 0.72:
        risk_label, risk_color = "HIGH", "#C2410C"
    else:
        risk_label, risk_color = "CRITICAL", "#991B1B"

    return {
        "en_script": en_script,
        "in_script": in_script,
        "en_tokens": en_tokens,
        "in_tokens": in_tokens,
        "en_words": en_words,
        "in_words": in_words,
        "en_bytes": en_bytes,
        "in_bytes": in_bytes,
        "fertility_en": round(fertility_en, 2),
        "fertility_in": fertility_in,
        "tax_ratio": tax_ratio,
        "byte_ratio": byte_ratio,
        "drift_risk": drift_risk,
        "risk_label": risk_label,
        "risk_color": risk_color,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def compute_atlas_pca(model_key: str) -> dict:
    """Compute 2D PCA map of all 9 Indian languages vs. English category anchors."""
    data = load_benchmarks()
    vecs: List[np.ndarray] = []
    rows: List[dict] = []

    for cat, a_vec in data["english_anchor_vectors"].items():
        vecs.append(np.asarray(a_vec, dtype=np.float64))
        rows.append({
            "label": f"EN Anchor · {cat}",
            "language": "English Anchor",
            "category": cat,
            "native": f"English centroid ({cat})",
            "english_gloss": cat,
            "drift": 0.0,
            "angular_deg": 0.0,
            "is_anchor": True,
        })

    for item in [*data["concepts"], *data["controls"]]:
        m = item["models"][model_key]
        vecs.append(np.asarray(m["vector"], dtype=np.float64))
        rows.append({
            "label": f"{item['romanized']} ({item['language']})",
            "language": item["language"],
            "category": item["category"],
            "native": item["native"],
            "english_gloss": item["english_gloss"],
            "drift": float(m["triangle_drift"]),
            "angular_deg": float(m["angular_shift_deg"]),
            "is_anchor": False,
        })

    mat = np.vstack(vecs)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(mat)
    for i, r in enumerate(rows):
        r["x"] = float(coords[i, 0])
        r["y"] = float(coords[i, 1])

    return {
        "df": pd.DataFrame(rows),
        "evr": [float(pca.explained_variance_ratio_[0]), float(pca.explained_variance_ratio_[1])],
    }


@st.cache_data(ttl=3600, show_spinner=False)
def compute_language_category_heatmap(model_key: str) -> pd.DataFrame:
    """Return 9-language x 4-category mean drift matrix."""
    data = load_benchmarks()
    langs = data["languages"]
    cats = data["categories"]
    all_items = [*data["concepts"], *data["controls"]]

    matrix = {}
    for cat in cats:
        col_vals = []
        for lang in langs:
            matches = [
                it["models"][model_key]["triangle_drift"]
                for it in all_items
                if it["language"] == lang and it["category"] == cat
            ]
            col_vals.append(round(float(np.mean(matches)), 3) if matches else np.nan)
        matrix[cat] = col_vals

    return pd.DataFrame(matrix, index=langs)


@st.cache_data(ttl=3600, show_spinner=False)
def build_export_payloads(model_key: str) -> Tuple[bytes, bytes, pd.DataFrame]:
    """Generate clean downloadable CSV and JSON audit reports."""
    data = load_benchmarks()
    rows = []
    for c in data["concepts"]:
        m = c["models"][model_key]
        rows.append({
            "Concept ID": c["id"],
            "Language": c["language"],
            "Script": c["script"],
            "Category": c["category"],
            "Native Term": c["native"],
            "Romanized": c["romanized"],
            "English Gloss": c["english_gloss"],
            "Model": model_key,
            "Sim(Orig, EN)": m["sim_orig_en"],
            "Sim(Orig, Back)": m["sim_orig_back"],
            "Sim(EN, Back)": m["sim_en_back"],
            "Triangle Drift (1 - mean)": m["triangle_drift"],
            "Angular Shift (deg)": m["angular_shift_deg"],
            "Token Fertility (x)": m["fertility_ratio"],
            "UTF-8 Byte Ratio (x)": m["byte_inflation"],
            "Anchor Repair Gain (%)": m["anchor_repair_gain_pct"],
            "Preservation Grade": m["grade"],
            "Human Meaning": c["human_meaning"],
        })

    df = pd.DataFrame(rows).sort_values("Triangle Drift (1 - mean)", ascending=False).reset_index(drop=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")

    json_obj = {
        "title": "Cross-Lingual Semantic Drift Audit — 9 Indian Languages",
        "author": data["author"],
        "model": model_key,
        "summary_metrics": data["summary_metrics"],
        "provenance": data["provenance"],
        "records": df.to_dict(orient="records"),
    }
    json_bytes = json.dumps(json_obj, ensure_ascii=False, indent=2).encode("utf-8")
    return csv_bytes, json_bytes, df


@st.cache_resource(show_spinner=False)
def load_cultural_bridges() -> dict:
    """Load the offline Universal Cultural Bridge dataset once per process."""
    if not BRIDGES_FILE.exists():
        raise FileNotFoundError("data/cultural_bridges.json not found.")
    with BRIDGES_FILE.open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=3600, show_spinner=False)
def build_bridges_export_payloads() -> Tuple[bytes, bytes, pd.DataFrame]:
    """Return downloadable CSV and JSON payloads for all Universal Cultural Bridges."""
    data = load_cultural_bridges()
    rows = []
    for b in data["bridges"]:
        for sib in b["soul_siblings"]:
            rows.append({
                "Indian Language": b["indian_language"],
                "Native Term": b["native_script"],
                "Romanized": b["romanized"],
                "Domain": b["domain"],
                "English Flattened Gloss": b["english_flattened_gloss"],
                "English Drift (1 - cos)": b["english_drift"],
                "Sister Culture": sib["culture"],
                "Sister Term": sib["term"],
                "Sister Native": sib["native"],
                "Region": sib["region"],
                "Cultural Resonance": sib["resonance"],
                "Sister Nuance": sib["nuance"],
                "Shared Human Truth": b["shared_human_truth"],
            })
    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    json_bytes = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    return csv_bytes, json_bytes, df
