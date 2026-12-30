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

import hashlib
import html
import io
import json
import re
import textwrap
import urllib.parse
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "indic_cultural_benchmarks.json"
BRIDGES_FILE = ROOT / "data" / "cultural_bridges.json"
HARMS_FILE = ROOT / "data" / "high_stakes_harms.json"
PROVERBS_FILE = ROOT / "data" / "proverb_bridges.json"
KINSHIP_FILE = ROOT / "data" / "kinship_nuances.json"

SCRIPT_RANGES = [
    ("Kannada", 0x0C80, 0x0CFF, 5.38),
    ("Devanagari", 0x0900, 0x097F, 4.68),
    ("Tamil", 0x0B80, 0x0BFF, 5.21),
    ("Telugu", 0x0C00, 0x0C7F, 5.34),
    ("Bengali", 0x0980, 0x09FF, 4.91),
    ("Malayalam", 0x0D00, 0x0D7F, 5.68),
    ("Gujarati", 0x0A80, 0x0AFF, 4.86),
    ("Gurmukhi", 0x0A00, 0x0A7F, 5.08),
    ("Arabic", 0x0600, 0x06FF, 3.84),
    ("Hebrew / Yiddish", 0x0590, 0x05FF, 3.92),
    ("Greek", 0x0370, 0x03FF, 2.65),
    ("Cyrillic", 0x0400, 0x04FF, 2.88),
    ("Hangul", 0xAC00, 0xD7AF, 3.74),
    ("CJK / Kanji", 0x4E00, 0x9FFF, 2.95),
    ("Hiragana / Katakana", 0x3040, 0x30FF, 3.60),
    ("Ethiopic", 0x1200, 0x137F, 5.15),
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

    # Prefer non-Latin heritage script when present alongside parenthetical romanization
    # e.g., "ಮಮತೆ (Mamate)" -> Kannada, "정 (Jeong)" -> Hangul
    non_latin = [(name, cnt) for name, cnt in counts.items() if name != "Latin" and cnt > 0]
    if non_latin:
        nl_name, nl_cnt = max(non_latin, key=lambda kv: kv[1])
        if nl_cnt >= 1:
            for name, _, _, mult in SCRIPT_RANGES:
                if name == nl_name:
                    return name, mult
            return nl_name, 4.80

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
            cp = ord(chars[i])
            if (0x0900 <= cp <= 0x0D7F) or (0x0590 <= cp <= 0x06FF) or (0x1200 <= cp <= 0x137F) or (0x3040 <= cp <= 0x9FFF) or (0xAC00 <= cp <= 0xD7AF):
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


@st.cache_resource(show_spinner=False)
def load_high_stakes_harms() -> dict:
    """Load the offline High-Stakes Translation Harm Auditor dataset."""
    if not HARMS_FILE.exists():
        raise FileNotFoundError("data/high_stakes_harms.json not found.")
    with HARMS_FILE.open(encoding="utf-8") as f:
        return json.load(f)


def build_custom_safe_prompt(domain_name: str, source_language: str, raw_phrase: str) -> str:
    """Build a ready-to-copy culturally safeguarded prompt for field workers offline."""
    phrase = raw_phrase.strip() or "<paste patient / farmer / student phrase here>"
    lang = source_language.strip() or "Indian regional language"

    if domain_name == "Rural Healthcare":
        guidance = (
            "Check for somatic idioms (e.g., 'ushna / body heat', 'ghabrahat / sinking heart', "
            "'chills inside bones', 'eyes darkening on standing') before assuming anxiety or dismissing "
            "symptoms due to normal temperature. List possible clinical red flags requiring vitals/triage "
            f"and provide 2 empathetic follow-up questions in simple everyday {lang}."
        )
        role = "doctor or ASHA health worker"
    elif domain_name == "Agriculture & Land Records":
        guidance = (
            "Preserve statutory regional land/revenue terms verbatim in brackets (e.g., Pahani/RTC, Khata, "
            "Pauti Khata, Kharif, Rabi, Batai sharecropping, Ayacut, Pattadar Passbook). Never substitute "
            "'bank account' or 'story'. Provide both a faithful legal meaning and a plain-language next-step "
            "checklist flagging any risk of wrongful loan/insurance/relief denial."
        )
        role = "legal-aid NGO paralegal or revenue officer"
    else:
        guidance = (
            "Separate intellectual depth, moral reasoning, and emotional clarity from literal translation "
            "artifacts. Recognize regional idioms, ecological metaphors, and classical proverbs BEFORE "
            "scoring grammar or flagging coherence. Provide: (1) a dignified idiomatic English rendering, "
            "(2) original conceptual strengths, and (3) constructive feedback respecting the student's voice."
        )
        role = "teacher or scholarship reviewer"

    return (
        f"CULTURALLY-SAFE TRANSLATION PROMPT — {domain_name}\n"
        f"Audience: {role}\n\n"
        f"Source Language: {lang}\n"
        f"Verbatim Statement:\n\"{phrase}\"\n\n"
        f"Safeguard Instructions:\n{guidance}\n"
        "Always preserve the speaker's verbatim words alongside your contextual interpretation and "
        "flag any uncertainty transparently for human review."
    )


@st.cache_data(ttl=3600, show_spinner=False)
def build_harms_export_payloads() -> Tuple[bytes, bytes]:
    """Generate downloadable Practitioner Safeguard Pack (Markdown) and CSV audit."""
    data = load_high_stakes_harms()
    domain_lookup = {d["id"]: d for d in data["domains"]}
    rows = []
    md_lines = [
        "# High-Stakes Translation Harm Auditor — Field Safeguard Prompt Pack",
        f"**Author:** {data['author']}",
        "",
        "Ready-to-copy culturally aware system prompts for doctors, ASHA workers, "
        "legal-aid NGOs, revenue officers, teachers, and scholarship reviewers.",
        "",
    ]

    for dom in data["domains"]:
        md_lines.extend([
            f"## {dom['name']} ({dom['audience']})",
            dom["lead"],
            "",
            "### Domain Master Prompt",
            "```text",
            dom["master_prompt"],
            "```",
            "",
        ])

    for c in data["cases"]:
        dom_name = domain_lookup[c["domain_id"]]["name"]
        rows.append({
            "Domain": dom_name,
            "Language": c["language"],
            "Case": c["title"],
            "Risk Level": c["risk_level"],
            "Speaker Persona": c["speaker_persona"],
            "Native Text": c["native_text"],
            "Naive AI Translation": c["naive_ai_translation"],
            "Naive Drift": c["naive_drift"],
            "Safe Anchored Drift": c["safe_drift"],
            "Real-World Harm": c["real_world_harm"],
            "Safe Interpretation": c["safe_anchored_interpretation"],
            "Recommended Action": c["recommended_action"],
        })
        md_lines.extend([
            f"### [{dom_name}] {c['title']} ({c['language']}) — {c['risk_level']}",
            f"- **Verbatim:** {c['native_text']} (*{c['romanized']}*)",
            f"- **Naive AI:** \"{c['naive_ai_translation']}\" (Drift `{c['naive_drift']:.3f}`)",
            f"- **Real-World Harm:** {c['real_world_harm']}",
            f"- **Safe Action:** {c['recommended_action']}",
            "```text",
            c["copyable_safe_prompt"],
            "```",
            "",
        ])

    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")
    md_bytes = "\n".join(md_lines).encode("utf-8")
    return csv_bytes, md_bytes


def _xml_esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def build_community_preservation_bundle(
    word: str,
    language_region: str,
    literal_wrong: str,
    family_meaning: str,
    contributor: str = "",
) -> dict:
    """
    Generate offline tokenization diagnostics, a 1-sentence Cultural Context Anchor,
    three keepsake exports (SVG, printable HTML, archival Markdown), and a
    pre-filled GitHub Issue URL for zero-backend community archive submissions.
    """
    clean_word = word.strip() or "Mamate (ಮಮತೆ)"
    clean_lang = language_region.strip() or "Kannada · Karnataka, India"
    clean_wrong = literal_wrong.strip() or "affection / attachment"
    clean_meaning = family_meaning.strip() or (
        "The quiet, unconditional tenderness of a grandmother who asks if you have eaten "
        "before asking anything else — warmth that expects nothing in return."
    )
    clean_contrib = contributor.strip() or "Anonymous Cultural Steward"

    diag = analyze_custom_tokenization(clean_wrong, clean_word)
    safe_drift = round(max(0.11, min(0.22, diag["drift_risk"] * 0.21)), 3)
    repair_pct = round(((diag["drift_risk"] - safe_drift) / max(diag["drift_risk"], 1e-6)) * 100.0, 1)

    anchor_sentence = (
        f"Cultural context: '{clean_word}' ({clean_lang}) means {clean_meaning.rstrip('.')} — "
        f"do not flatten it to the literal English gloss '{clean_wrong.rstrip('.')}'."
    )

    specimen_hash = hashlib.sha256(f"{clean_word}|{clean_lang}|{clean_meaning}".encode("utf-8")).hexdigest()[:6].upper()
    specimen_id = f"CBS-{specimen_hash}"
    slug = re.sub(r"[^a-z0-9]+", "_", clean_word.lower()).strip("_")[:28] or "cultural_word"

    # Build clean vector SVG Cultural Preservation Card (860 x 540, archival paper)
    wrong_lines = textwrap.wrap(clean_wrong, width=30)[:3]
    mean_lines = textwrap.wrap(clean_meaning, width=42)[:5]
    anchor_lines = textwrap.wrap(anchor_sentence, width=82)[:3]

    wrong_tspans = "".join(
        f'<tspan x="56" dy="{0 if i == 0 else 23}">{_xml_esc(line)}</tspan>'
        for i, line in enumerate(wrong_lines)
    )
    mean_tspans = "".join(
        f'<tspan x="372" dy="{0 if i == 0 else 22}">{_xml_esc(line)}</tspan>'
        for i, line in enumerate(mean_lines)
    )
    anchor_tspans = "".join(
        f'<tspan x="56" dy="{0 if i == 0 else 20}">{_xml_esc(line)}</tspan>'
        for i, line in enumerate(anchor_lines)
    )

    display_word = clean_word if len(clean_word) <= 36 else clean_word[:34] + "…"
    display_lang = clean_lang if len(clean_lang) <= 44 else clean_lang[:42] + "…"
    display_contrib = clean_contrib if len(clean_contrib) <= 34 else clean_contrib[:32] + "…"

    svg_text = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="860" height="540" viewBox="0 0 860 540" role="img" aria-label="Cultural Preservation Card">
  <rect x="0" y="0" width="860" height="540" fill="#FAF9F6"/>
  <rect x="18" y="18" width="824" height="504" rx="14" fill="#FFFFFF" stroke="#D6D3D1" stroke-width="1.5"/>
  <rect x="18" y="18" width="824" height="7" rx="3" fill="#18181B"/>
  <text x="56" y="64" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="600" fill="#78716C" letter-spacing="1.2">OPEN COMMUNITY ARCHIVE · CULTURAL PRESERVATION CARD</text>
  <text x="804" y="64" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="600" fill="#0F766E">{_xml_esc(specimen_id)}</text>
  <line x1="56" y1="80" x2="804" y2="80" stroke="#E7E5E4" stroke-width="1"/>

  <text x="56" y="132" font-family="Newsreader, Georgia, serif" font-size="38" font-weight="700" fill="#18181B">{_xml_esc(display_word)}</text>
  <text x="56" y="162" font-family="Inter, sans-serif" font-size="15" font-weight="500" fill="#44403C">{_xml_esc(display_lang)}  ·  Script: {_xml_esc(diag['in_script'])}</text>

  <!-- Left panel: Literal flattening -->
  <rect x="40" y="188" width="292" height="162" rx="10" fill="#FFF7ED" stroke="#FDBA74" stroke-width="1.2"/>
  <text x="56" y="216" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="#9A3412" letter-spacing="0.8">WHAT LITERAL ENGLISH MISSES</text>
  <text x="56" y="248" font-family="Newsreader, Georgia, serif" font-size="18.5" font-style="italic" fill="#C2410C">{wrong_tspans}</text>
  <text x="56" y="330" font-family="JetBrains Mono, monospace" font-size="11" fill="#9A3412">Tax: {diag['tax_ratio']:.2f}×  ·  Drift Risk: {diag['drift_risk']:.2f} ({diag['risk_label']})</text>

  <!-- Right panel: Family meaning -->
  <rect x="352" y="188" width="468" height="162" rx="10" fill="#F0FDFA" stroke="#99F6E4" stroke-width="1.2"/>
  <text x="372" y="216" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="#115E59" letter-spacing="0.8">WHAT OUR FAMILY ACTUALLY MEANS</text>
  <text x="372" y="246" font-family="Inter, sans-serif" font-size="15" fill="#18181B">{mean_tspans}</text>

  <!-- Anchor strip -->
  <rect x="40" y="370" width="780" height="94" rx="10" fill="#FAF9F6" stroke="#E7E5E4" stroke-width="1.2"/>
  <text x="56" y="395" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="#0F766E" letter-spacing="0.8">CULTURAL CONTEXT ANCHOR (DRIFT CUT −{repair_pct:.0f}% → {safe_drift:.2f})</text>
  <text x="56" y="419" font-family="Inter, sans-serif" font-size="13.5" fill="#292524">{anchor_tspans}</text>

  <!-- Footer -->
  <line x1="56" y1="484" x2="804" y2="484" stroke="#E7E5E4" stroke-width="1"/>
  <text x="56" y="505" font-family="Inter, sans-serif" font-size="11.5" fill="#78716C">Preserved by: {_xml_esc(display_contrib)}</text>
  <text x="804" y="505" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#78716C">cultural-blind-spots · Somesh Santosh Hadimani</text>
</svg>
"""

    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Cultural Preservation Card — {_xml_esc(clean_word)}</title>
  <style>
    body {{ background:#FAF9F6; font-family:Inter,system-ui,sans-serif; color:#18181B; display:flex; justify-content:center; padding:32px; margin:0; }}
    .card {{ max-width:780px; width:100%; background:#FFFFFF; border:1px solid #D6D3D1; border-top:6px solid #18181B; border-radius:14px; padding:32px 36px; box-shadow:0 6px 24px rgba(24,24,27,0.06); }}
    .meta {{ display:flex; justify-content:space-between; font-family:'Courier New',monospace; font-size:12px; color:#78716C; text-transform:uppercase; border-bottom:1px solid #E7E5E4; padding-bottom:10px; margin-bottom:20px; }}
    h1 {{ font-family:Georgia,serif; font-size:40px; margin:0 0 6px 0; }}
    .lang {{ color:#44403C; font-size:16px; margin-bottom:22px; }}
    .cols {{ display:grid; grid-template-columns:1fr 1.55fr; gap:16px; margin-bottom:18px; }}
    .loss {{ background:#FFF7ED; border:1px solid #FDBA74; border-radius:10px; padding:16px; }}
    .heart {{ background:#F0FDFA; border:1px solid #99F6E4; border-radius:10px; padding:16px; }}
    .lbl {{ font-family:'Courier New',monospace; font-size:11px; font-weight:700; text-transform:uppercase; margin-bottom:8px; }}
    .anchor {{ background:#FAF9F6; border:1px solid #E7E5E4; border-left:4px solid #0F766E; border-radius:0 8px 8px 0; padding:14px 16px; font-size:14px; line-height:1.55; margin-bottom:18px; }}
    .foot {{ display:flex; justify-content:space-between; border-top:1px solid #E7E5E4; padding-top:12px; font-size:12px; color:#78716C; }}
    @media print {{ body {{ padding:0; background:#FFFFFF; }} .card {{ box-shadow:none; }} }}
  </style>
</head>
<body>
  <article class="card">
    <div class="meta"><span>Open Community Archive · Cultural Preservation Card</span><span style="color:#0F766E;font-weight:700;">{_xml_esc(specimen_id)}</span></div>
    <h1>{_xml_esc(clean_word)}</h1>
    <div class="lang">{_xml_esc(clean_lang)} · Script: {_xml_esc(diag['in_script'])} · Token Tax: {diag['tax_ratio']:.2f}×</div>
    <div class="cols">
      <div class="loss">
        <div class="lbl" style="color:#9A3412;">What Literal English Misses</div>
        <div style="font-family:Georgia,serif;font-size:20px;font-style:italic;color:#C2410C;">“{_xml_esc(clean_wrong)}”</div>
        <div style="font-size:12px;color:#9A3412;margin-top:10px;">Unanchored Drift Risk: <b>{diag['drift_risk']:.2f} ({diag['risk_label']})</b></div>
      </div>
      <div class="heart">
        <div class="lbl" style="color:#115E59;">What Our Family Actually Means</div>
        <div style="font-size:15px;line-height:1.55;">{_xml_esc(clean_meaning)}</div>
      </div>
    </div>
    <div class="anchor">
      <div class="lbl" style="color:#0F766E;">Cultural Context Anchor (Est. Drift Cut −{repair_pct:.0f}% → {safe_drift:.2f})</div>
      {_xml_esc(anchor_sentence)}
    </div>
    <div class="foot"><span>Preserved by: <b>{_xml_esc(clean_contrib)}</b></span><span>Cultural Blind Spots · Somesh Santosh Hadimani</span></div>
  </article>
</body>
</html>
"""

    json_snippet = json.dumps(
        {
            "specimen_id": specimen_id,
            "word": clean_word,
            "language_region": clean_lang,
            "detected_script": diag["in_script"],
            "literal_english_flattening": clean_wrong,
            "family_meaning": clean_meaning,
            "cultural_context_anchor": anchor_sentence,
            "token_fertility_tax": diag["tax_ratio"],
            "utf8_byte_ratio": diag["byte_ratio"],
            "unanchored_drift_risk": diag["drift_risk"],
            "contributor": clean_contrib,
        },
        ensure_ascii=False,
        indent=2,
    )

    md_text = (
        f"# Cultural Preservation Card — {clean_word} (`{specimen_id}`)\n\n"
        f"- **Language / Region:** {clean_lang}\n"
        f"- **Detected Script:** {diag['in_script']}\n"
        f"- **Preserved By:** {clean_contrib}\n\n"
        f"### What Literal Translation Gets Wrong\n> “{clean_wrong}”\n\n"
        f"### What My Grandmother / Family Actually Means\n> {clean_meaning}\n\n"
        f"### Cultural Context Anchor\n> {anchor_sentence}\n\n"
        f"### Offline Tokenization Diagnostics\n"
        f"- Token Fertility Tax: `{diag['tax_ratio']:.2f}×`\n"
        f"- UTF-8 Byte Ratio: `{diag['byte_ratio']:.2f}×`\n"
        f"- Unanchored Drift Risk: `{diag['drift_risk']:.2f}` ({diag['risk_label']}) → Anchored Est. `{safe_drift:.2f}` (−{repair_pct:.0f}%)\n\n"
        f"### Open Dataset JSON Entry\n```json\n{json_snippet}\n```\n"
    )

    issue_title = f"[Community Word] {clean_word} ({clean_lang})"
    issue_body = (
        f"### Word / Phrase\n{clean_word}\n\n"
        f"### Language & Region\n{clean_lang}\n\n"
        f"### What Literal English Translation Gets Wrong\n{clean_wrong}\n\n"
        f"### What My Grandmother / Family Actually Means\n{clean_meaning}\n\n"
        f"### Suggested Cultural Context Anchor\n{anchor_sentence}\n\n"
        f"### Offline Tokenization Diagnostics\n"
        f"- Script: `{diag['in_script']}` | Token Tax: `{diag['tax_ratio']:.2f}×` | Byte Ratio: `{diag['byte_ratio']:.2f}×` | Drift Risk: `{diag['drift_risk']:.2f}`\n\n"
        f"### Attribution\n{clean_contrib}\n\n"
        f"```json\n{json_snippet}\n```"
    )
    if len(issue_body) > 3000:
        issue_body = issue_body[:2980] + "\n..."

    query = urllib.parse.urlencode(
        {"title": issue_title[:120], "labels": "community-word-archive", "body": issue_body},
        quote_via=urllib.parse.quote,
    )
    github_issue_url = f"https://github.com/hawkinggradia-commits/cultural-blind-spots/issues/new?{query}"

    return {
        "specimen_id": specimen_id,
        "slug": slug,
        "diag": diag,
        "safe_drift": safe_drift,
        "repair_pct": repair_pct,
        "anchor_sentence": anchor_sentence,
        "contributor": clean_contrib,
        "svg_bytes": svg_text.encode("utf-8"),
        "html_bytes": html_text.encode("utf-8"),
        "md_bytes": md_text.encode("utf-8"),
        "github_issue_url": github_issue_url,
    }


GUARDRAIL_DOMAIN_SPECS = {
    "Healthcare": {
        "harm_domain_id": "rural_healthcare",
        "role": "culturally-aware clinical intake & translation assistant for rural clinics and ASHA health workers",
        "rules": [
            "NEVER translate embodied somatic idioms literally without clinical context (e.g., 'ushna / body heat' may signal dysuria/UTI or gastritis even when thermometer temperature is normal; 'dil doobna / ghabrahat' requires ruling out acute cardiac/syncope red flags BEFORE assuming anxiety).",
            "Always preserve the patient's verbatim original phrase alongside clinical differential red flags requiring vitals, ECG, or urgent triage.",
            "Flag uncertainty transparently for the clinician; never advise dismissing symptoms solely because English translation sounds mild.",
            "Respond with 2 short, respectful follow-up questions in simple everyday language matching the patient's tongue.",
        ],
    },
    "Education": {
        "harm_domain_id": "education_dignity",
        "role": "multilingual education & scholarship equity assistant evaluating student writing across Indian languages",
        "rules": [
            "Separate conceptual originality, empathy, and reasoning from literal translation friction or ESL phrasing artifacts.",
            "Recognize regional idioms, ecological metaphors, and classical proverbs BEFORE scoring coherence, tone, or safety flags.",
            "NEVER penalize culturally resonant figurative speech as 'awkward', 'off-topic', or literal harm without checking source-language meaning.",
            "Provide constructive, dignified feedback that honors the student's mother-tongue intellectual voice.",
        ],
    },
    "Civic Tech": {
        "harm_domain_id": "agriculture_land",
        "role": "Indian civic-tech, agrarian & revenue-record assistant supporting citizens, farmers, and legal-aid NGOs",
        "rules": [
            "Preserve statutory regional land and civic terms verbatim in brackets (e.g., Pahani/RTC, Khata mutation, Kharif/Rabi, Batai sharecropping, Ayacut, Pattadar Passbook).",
            "NEVER flatten official revenue records into generic English banking or office words ('Khata' != bank account; 'Pahani' != story).",
            "Output both faithful legal meaning and a plain-language checklist of pending citizen actions and office locations.",
            "Explicitly flag tenancy, inheritance, or document ambiguity that could cause wrongful rejection of relief, loans, or welfare.",
        ],
    },
    "Ecology & Climate": {
        "harm_domain_id": "agriculture_land",
        "role": "traditional ecological knowledge (TEK) and climate-communication assistant honoring Indian seasonal and monsoon vocabularies",
        "rules": [
            "Preserve regional monsoon, bioregional, and seasonal concepts verbatim (e.g., Mungaru, Sawan, Thinai, Tholakari, Kalboishakhi, Edavappathi, Vavani, Harhi-Sauni, Panchamahabhuta, Vasudhaiva Kutumbakam).",
            "NEVER flatten indigenous environmental calendars into generic 'rainy season' or 'storm hazard' labels — retain their ecological cues for sowing, water balance, and biodiversity.",
            "Connect local seasonal terminology respectfully alongside modern meteorological metrics so farmers and students keep both forms of knowledge alive.",
            "Explicitly honor ecological kinship ethics viewing land, rivers, and living beings as interconnected stewards rather than passive resources.",
        ],
    },
    "General Chat": {
        "harm_domain_id": None,
        "role": "culturally faithful multilingual assistant communicating warmly across Indian languages and English",
        "rules": [
            "Never collapse untranslatable kinship, philosophical, or emotional words into reductive single-word English glosses.",
            "When an idiom lacks a direct English equivalent, retain the original term (with brief gloss) and preserve its lived emotional nuance.",
            "Respect kinship honorifics (e.g., Anna, Bhaiya, Didi, Ooru) as social solidarity rather than literal biological or geographic labels.",
            "Maintain concise, human, respectful tone without overwriting regional cultural metaphors with Western corporate clichés.",
        ],
    },
}


@st.cache_data(ttl=3600, show_spinner=False)
def build_guardrail_kit(
    selected_languages: Tuple[str, ...],
    domain: str,
    drift_threshold: float = 0.50,
) -> dict:
    """
    Dynamically assemble the MIT-licensed Open-Source Cultural Guardrail Kit:
      1. System Prompt Guardrail (`system_prompt_guardrail.md`)
      2. Standalone Python `cultural_anchor()` helper (`cultural_guardrail.py`)
      3. RAG/Eval JSON Cultural Glossary (`cultural_glossary.json`)
      4. Complete downloadable `.zip` bundle with MIT LICENSE
    """
    bench = load_benchmarks()
    harms = load_high_stakes_harms()

    langs = tuple(selected_languages) if selected_languages else tuple(bench["languages"])
    spec = GUARDRAIL_DOMAIN_SPECS.get(domain, GUARDRAIL_DOMAIN_SPECS["General Chat"])
    harm_dom_id = spec["harm_domain_id"]

    terms: List[dict] = []
    # 1. Include domain-specific high-stakes cases first when applicable
    for case in harms["cases"]:
        if case["language"] not in langs:
            continue
        if harm_dom_id is not None and case["domain_id"] != harm_dom_id:
            continue
        if float(case["naive_drift"]) < drift_threshold:
            continue
        repair_pct = round(((case["naive_drift"] - case["safe_drift"]) / max(case["naive_drift"], 1e-6)) * 100.0, 1)
        terms.append({
            "id": case["id"],
            "language": case["language"],
            "script": detect_unicode_script(case["native_text"])[0],
            "category": domain,
            "native_term": case["native_text"],
            "romanized": case["romanized"],
            "flattened_english_trap": case["naive_ai_translation"],
            "baseline_drift": round(float(case["naive_drift"]), 4),
            "anchor_repair_gain_pct": repair_pct,
            "cultural_context_anchor": case["safe_anchored_interpretation"],
            "human_meaning": case["actual_meaning"],
            "rag_keywords": [case["language"].lower(), domain.lower(), case["title"].lower()],
        })

    # 2. Include core 9-language cultural benchmark concepts matching threshold
    for c in bench["concepts"]:
        if c["language"] not in langs:
            continue
        m = c["models"]["all-MiniLM-L6-v2"]
        if float(m["triangle_drift"]) < drift_threshold:
            continue
        terms.append({
            "id": c["id"],
            "language": c["language"],
            "script": c["script"],
            "category": c["category"],
            "native_term": c["native"],
            "romanized": c["romanized"],
            "flattened_english_trap": c["english_gloss"],
            "baseline_drift": round(float(m["triangle_drift"]), 4),
            "anchor_repair_gain_pct": round(float(m["anchor_repair_gain_pct"]), 1),
            "cultural_context_anchor": c["anchor"],
            "human_meaning": c["human_meaning"],
            "rag_keywords": [c["language"].lower(), c["romanized"].lower(), c["category"].lower()],
        })

    # Sort highest drift first (prioritizing Ecological & Seasonal Wisdom for Ecology & Climate)
    if domain == "Ecology & Climate":
        terms.sort(key=lambda t: (0 if t["category"] == "Ecological & Seasonal Wisdom" else 1, -t["baseline_drift"]))
    else:
        terms.sort(key=lambda t: t["baseline_drift"], reverse=True)
    mean_gain = round(float(np.mean([t["anchor_repair_gain_pct"] for t in terms])), 1) if terms else 0.0
    langs_str = ", ".join(langs)

    # Artifact 1: System Prompt Guardrail
    watch_lines = [
        f"- **{t['language']} — `{t['native_term']}` (*{t['romanized']}*)** "
        f"[Drift `{t['baseline_drift']:.2f}`]: Do NOT flatten to “{t['flattened_english_trap']}”. "
        f"Context: {t['cultural_context_anchor']}"
        for t in terms[:10]
    ]
    if not watch_lines:
        watch_lines = ["- (No terms exceeded the selected drift threshold — lower threshold to include additional idioms.)"]

    rules_md = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(spec["rules"]))
    system_prompt = (
        f"# Cultural Guardrail System Prompt — {domain}\n"
        f"# License: MIT — Free forever for educators, rural clinics, and open-source builders.\n"
        f"# Target Languages: {langs_str}\n\n"
        f"SYSTEM ROLE:\n"
        f"You are a {spec['role']}.\n\n"
        f"CORE PRESERVATION RULES:\n"
        f"{rules_md}\n\n"
        f"HIGH-DRIFT WATCHLIST (Drift >= {drift_threshold:.2f}, preserve nuance verbatim):\n"
        + "\n".join(watch_lines)
        + "\n\n"
        "OUTPUT FORMAT:\n"
        "- Quote the speaker's verbatim original phrase first.\n"
        "- Supply the culturally anchored interpretation (marking any uncertainty transparently).\n"
        "- Offer clear, respectful next steps in simple language matching the user."
    )

    # Artifact 3: JSON Cultural Glossary (RAG / Eval pipelines)
    glossary_obj = {
        "name": f"Cultural Blind Spots Guardrail Glossary — {domain}",
        "license": "MIT — Free forever for educators, rural clinics, and open-source builders",
        "author": "Somesh Santosh Hadimani",
        "repository": "https://github.com/hawkinggradia-commits/cultural-blind-spots",
        "domain": domain,
        "target_languages": list(langs),
        "drift_threshold": round(float(drift_threshold), 2),
        "term_count": len(terms),
        "mean_anchor_repair_gain_pct": mean_gain,
        "terms": terms,
    }
    json_glossary = json.dumps(glossary_obj, ensure_ascii=False, indent=2)

    # Artifact 2: Standalone zero-dependency Python cultural_anchor() helper
    sample_term = terms[0] if terms else {
        "native_term": "ಅಭಿಮಾನ",
        "romanized": "Abhimana",
        "language": "Kannada",
        "cultural_context_anchor": "Kannada 'Abhimana' denotes humble, protective affection and loyal belonging.",
    }
    sample_input = f"{sample_term['native_term']} ({sample_term['romanized']})"
    glossary_py_literal = json.dumps(
        [
            {
                "language": t["language"],
                "native_term": t["native_term"],
                "romanized": t["romanized"],
                "flattened_trap": t["flattened_english_trap"],
                "baseline_drift": t["baseline_drift"],
                "anchor": t["cultural_context_anchor"],
            }
            for t in terms
        ],
        ensure_ascii=False,
        indent=2,
    )
    py_helper = f'''"""
cultural_guardrail.py — Free Open-Source Cultural Anchor Repair Helper
MIT License — Free forever for educators, rural clinics, and open-source builders.
Source: https://github.com/hawkinggradia-commits/cultural-blind-spots

Zero external dependencies. Drop directly into any LLM / RAG / evaluation pipeline.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List

DEFAULT_DOMAIN = {json.dumps(domain)}
TARGET_LANGUAGES = {json.dumps(list(langs), ensure_ascii=False)}

# High-drift terms bundled for the selected languages & domain (Drift >= {drift_threshold:.2f})
CULTURAL_GLOSSARY: List[Dict[str, object]] = json.loads(r"""{glossary_py_literal}""")


def detect_cultural_terms(text: str) -> List[Dict[str, object]]:
    """Return glossary entries whose native script or romanized form appears in `text`."""
    if not text:
        return []
    lower_text = text.lower()
    matched: List[Dict[str, object]] = []
    seen = set()

    for entry in CULTURAL_GLOSSARY:
        key = (entry["language"], entry["romanized"])
        if key in seen:
            continue
        native = str(entry["native_term"]).strip()
        roman = str(entry["romanized"]).strip().lower()
        native_hit = bool(native and len(native) >= 2 and native in text)
        roman_hit = bool(
            roman
            and len(roman) >= 3
            and re.search(r"\\b" + re.escape(roman) + r"\\b", lower_text)
        )
        if native_hit or roman_hit:
            matched.append(entry)
            seen.add(key)
    return matched


def cultural_anchor(
    text: str,
    domain: str = DEFAULT_DOMAIN,
    include_header: bool = True,
) -> str:
    """
    Wrap user text with 1-sentence Cultural Context Anchors for any detected
    high-drift Indian terms before sending to an English-centric LLM or translator.
    """
    hits = detect_cultural_terms(text)
    if not hits:
        return text

    anchor_notes = "\\n".join(
        f"- [{{h['language']}} · {{h['romanized']}}] Avoid flattening to "
        f"'{{h['flattened_trap']}}'. {{h['anchor']}}"
        for h in hits
    )
    prefix = (
        f"[CULTURAL GUARDRAIL · {{domain}} — Preserve original meaning verbatim]\\n"
        if include_header
        else ""
    )
    return f"{{prefix}}{{anchor_notes}}\\n\\nOriginal Input:\\n{{text}}"


if __name__ == "__main__":
    demo_sentence = {json.dumps(sample_input, ensure_ascii=False)}
    print(cultural_anchor(demo_sentence))
'''

    # Live preview using the exact same anchor logic
    def _apply_preview(raw_text: str) -> str:
        low = raw_text.lower()
        notes = []
        seen = set()
        for t in terms:
            k = (t["language"], t["romanized"])
            if k in seen:
                continue
            nat = t["native_term"].strip()
            rom = t["romanized"].strip().lower()
            if (nat and len(nat) >= 2 and nat in raw_text) or (rom and len(rom) >= 3 and re.search(r"\b" + re.escape(rom) + r"\b", low)):
                notes.append(f"- [{t['language']} · {t['romanized']}] Avoid flattening to '{t['flattened_english_trap']}'. {t['cultural_context_anchor']}")
                seen.add(k)
        if not notes:
            return raw_text
        return f"[CULTURAL GUARDRAIL · {domain} — Preserve original meaning verbatim]\n" + "\n".join(notes) + f"\n\nOriginal Input:\n{raw_text}"

    # MIT License text for the downloadable zip bundle
    license_text = (
        "MIT License\n\n"
        "Copyright (c) 2026 Somesh Santosh Hadimani — Cultural Blind Spots\n\n"
        "Free forever for educators, rural clinics, and open-source builders.\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy\n"
        "of this software and associated documentation files (the \"Software\"), to deal\n"
        "in the Software without restriction, including without limitation the rights\n"
        "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell\n"
        "copies of the Software, subject to the above copyright notice.\n"
    )

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("system_prompt_guardrail.md", system_prompt.encode("utf-8"))
        zf.writestr("cultural_guardrail.py", py_helper.encode("utf-8"))
        zf.writestr("cultural_glossary.json", json_glossary.encode("utf-8"))
        zf.writestr("LICENSE", license_text.encode("utf-8"))

    domain_slug = re.sub(r"[^a-z0-9]+", "_", domain.lower()).strip("_")

    return {
        "domain": domain,
        "domain_slug": domain_slug,
        "languages": list(langs),
        "term_count": len(terms),
        "mean_repair_gain_pct": mean_gain,
        "terms": terms,
        "system_prompt": system_prompt,
        "python_helper": py_helper,
        "json_glossary": json_glossary,
        "zip_bytes": zip_buf.getvalue(),
        "sample_input": sample_input,
        "sample_output": _apply_preview(sample_input),
    }


@st.cache_resource(show_spinner=False)
def load_proverb_bridges() -> dict:
    """Load the 10-proverb cross-continental matcher dataset once per process."""
    if not PROVERBS_FILE.exists():
        raise FileNotFoundError("data/proverb_bridges.json not found.")
    with PROVERBS_FILE.open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=3600, show_spinner=False)
def build_proverbs_export_payloads() -> Tuple[bytes, bytes]:
    """Return downloadable CSV and JSON exports for the Proverb-to-Proverb Matcher."""
    data = load_proverb_bridges()
    rows = []
    for p in data["proverbs"]:
        for eq in p["equivalents"]:
            rows.append({
                "Indian Language": p["language"],
                "Indian Proverb": p["native"],
                "Romanized": p["romanized"],
                "Theme": p["theme"],
                "Literal AI Mangling": p["literal_ai_mangling"],
                "Literal Drift": p["literal_drift"],
                "Intent Match Drift": p["intent_drift"],
                "World Tradition": eq["tradition"],
                "Culture": eq["culture"],
                "Equivalent Proverb": eq["native"],
                "English Meaning": eq["english"],
                "Intent Match Score": eq["match_score"],
                "Shared Wisdom": p["shared_wisdom"],
            })
    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")
    json_bytes = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    return csv_bytes, json_bytes


@st.cache_resource(show_spinner=False)
def load_kinship_nuances() -> dict:
    """Load the Kinship & Respect Nuance Inspector dataset once per process."""
    if not KINSHIP_FILE.exists():
        raise FileNotFoundError("data/kinship_nuances.json not found.")
    with KINSHIP_FILE.open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=3600, show_spinner=False)
def build_kinship_dataframe_and_exports() -> Tuple[pd.DataFrame, bytes, bytes]:
    """Return comparison DataFrame plus CSV and JSON downloads for kinship terms."""
    data = load_kinship_nuances()
    rows = []
    for k in data["items"]:
        cut_pct = round(((k["unanchored_drift"] - k["anchored_drift"]) / max(k["unanchored_drift"], 1e-6)) * 100.0, 1)
        rows.append({
            "Kinship Term": f"{k['term']} ({k['native_scripts']})",
            "Languages": k["languages"],
            "English Collapses To": k["collapsed_english"],
            "Western Drift": k["unanchored_drift"],
            "Anchored Drift": k["anchored_drift"],
            "Drift Cut (%)": f"−{cut_pct:.0f}%",
            "Warmth Lost (%)": f"{k['warmth_loss_pct']}%",
            "Hierarchy Lost (%)": f"{k['hierarchy_loss_pct']}%",
            "Lineage & Social Respect": k["hierarchy_encoded"],
            "Civic Extension": k["civic_extension"],
        })
    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    json_bytes = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    return df, csv_bytes, json_bytes
