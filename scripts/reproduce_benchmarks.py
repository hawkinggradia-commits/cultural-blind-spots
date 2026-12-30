"""
scripts/reproduce_benchmarks.py
Standalone, reproducible end-to-end research script for the Three-Way Cosine
Similarity Triangle, Cultural Context Anchor Repair, and Subword Tokenization
Fertility audit across 9 Indian languages.

This script is intentionally isolated from `app.py` and `streamlit_app.py` so
that Streamlit Community Cloud never imports PyTorch or `sentence-transformers`
and remains well within its ~1 GB RAM budget (<2s cold boot).

Equations Implemented
---------------------
1. Cosine Similarity:
       cos(u, v) = (u · v) / (||u||_2 * ||v||_2)  in [-1, 1]
2. Three-Way Triangle Drift:
       D_tri = 1 - (cos(v_orig, v_en) + cos(v_orig, v_back)) / 2
3. Angular Meaning Shift (degrees):
       theta = arccos(clip(cos(v_orig, v_en), -1, 1)) * (180 / pi)
4. Cultural Anchor Repair Gain (%):
       G_anchor = ((D_unanchored - D_anchored) / max(D_unanchored, 1e-6)) * 100
5. Subword Tokenization Fertility Ratio (Tokenization Tax):
       tau_tax = (N_tok(Indic) / N_word(Indic)) / (N_tok(EN) / N_word(EN))

Usage Examples
--------------
# 1. Verify mathematical consistency of the precomputed JSON (no PyTorch needed):
    python scripts/reproduce_benchmarks.py --verify-precomputed

# 2. Run live inference locally with the English-centric baseline:
    pip install sentence-transformers
    python scripts/reproduce_benchmarks.py

# 3. Run live inference with a multilingual or Indic-aligned encoder and export:
    python scripts/reproduce_benchmarks.py \
        --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
        --output-csv results/reproduced_multilingual.csv \
        --output-json results/reproduced_multilingual.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH: Path = ROOT / "data" / "indic_cultural_benchmarks.json"
DEFAULT_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclasses.dataclass(frozen=True)
class BenchmarkItem:
    """Single cultural concept or literal control entry loaded from the benchmark JSON."""

    item_id: str
    language: str
    script: str
    category: str
    native: str
    romanized: str
    english_gloss: str
    back_translation: str
    cultural_anchor: str
    is_control: bool


@dataclasses.dataclass(frozen=True)
class TriangleAuditRecord:
    """Per-item output of the Three-Way Cosine Similarity Triangle pipeline."""

    item_id: str
    language: str
    script: str
    category: str
    native: str
    romanized: str
    english_gloss: str
    is_control: bool
    model_name: str
    sim_orig_en: float
    sim_orig_back: float
    sim_en_back: float
    triangle_drift: float
    angular_shift_deg: float
    anchored_sim: float
    anchored_drift: float
    anchor_repair_gain_pct: float
    fertility_ratio: float


def set_deterministic_seed(seed: int = 42) -> None:
    """Seed NumPy (and PyTorch when installed) for reproducible local execution."""
    np.random.seed(seed)
    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization onto the unit hypersphere with numerical floor."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        norm = max(float(np.linalg.norm(arr)), 1e-12)
        return arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors, clipped to [-1.0, 1.0]."""
    u_unit = l2_normalize(np.asarray(u, dtype=np.float64))
    v_unit = l2_normalize(np.asarray(v, dtype=np.float64))
    return float(np.clip(float(np.dot(u_unit, v_unit)), -1.0, 1.0))


def compute_triangle_metrics(
    vec_orig: np.ndarray,
    vec_en: np.ndarray,
    vec_back: np.ndarray,
    vec_anchored: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute Three-Way Cosine Similarity Triangle metrics from unit embeddings.

    Parameters
    ----------
    vec_orig:
        Embedding of the native Indian-language concept.
    vec_en:
        Embedding of the flattened English pivot gloss.
    vec_back:
        Embedding of the back-translated concept.
    vec_anchored:
        Optional embedding of the English gloss prepended with a 1-sentence
        Cultural Context Anchor.

    Returns
    -------
    dict[str, float]
        Dictionary containing pairwise similarities, triangle drift, angular
        shift in degrees, and optional Cultural Anchor repair gain (%).
    """
    sim_oe = cosine_similarity(vec_orig, vec_en)
    sim_ob = cosine_similarity(vec_orig, vec_back)
    sim_eb = cosine_similarity(vec_en, vec_back)

    triangle_drift = 1.0 - (sim_oe + sim_ob) / 2.0
    angular_shift_deg = math.degrees(math.acos(float(np.clip(sim_oe, -1.0, 1.0))))

    if vec_anchored is not None:
        anchored_sim = cosine_similarity(vec_orig, vec_anchored)
        anchored_drift = 1.0 - anchored_sim
        repair_gain_pct = ((triangle_drift - anchored_drift) / max(triangle_drift, 1e-6)) * 100.0
    else:
        anchored_sim = sim_oe
        anchored_drift = triangle_drift
        repair_gain_pct = 0.0

    return {
        "sim_orig_en": sim_oe,
        "sim_orig_back": sim_ob,
        "sim_en_back": sim_eb,
        "triangle_drift": triangle_drift,
        "angular_shift_deg": angular_shift_deg,
        "anchored_sim": anchored_sim,
        "anchored_drift": anchored_drift,
        "anchor_repair_gain_pct": repair_gain_pct,
    }


def measure_subword_fertility(tokenizer: Any, native_text: str, english_text: str) -> float:
    """
    Measure the exact WordPiece/SentencePiece Tokenization Tax ratio using a
    HuggingFace tokenizer attached to a SentenceTransformer checkpoint.
    """
    n_words_native = max(1, len(native_text.split()))
    n_words_en = max(1, len(english_text.split()))

    toks_native = tokenizer.tokenize(native_text)
    toks_en = tokenizer.tokenize(english_text)

    fert_native = max(1, len(toks_native)) / n_words_native
    fert_en = max(1, len(toks_en)) / n_words_en
    return round(float(fert_native / max(fert_en, 1e-6)), 2)


def load_benchmark_items(json_path: Path) -> list[BenchmarkItem]:
    """Load all cultural concepts and literal controls from the benchmark JSON."""
    if not json_path.exists():
        raise FileNotFoundError(f"Benchmark file not found: {json_path}")

    with json_path.open(encoding="utf-8") as fh:
        payload = json.load(fh)

    items: list[BenchmarkItem] = []
    for c in payload["concepts"]:
        items.append(
            BenchmarkItem(
                item_id=str(c["id"]),
                language=str(c["language"]),
                script=str(c["script"]),
                category=str(c["category"]),
                native=str(c["native"]),
                romanized=str(c["romanized"]),
                english_gloss=str(c["english_gloss"]),
                back_translation=str(c.get("back_trans_unanchored", c["english_gloss"])),
                cultural_anchor=str(c.get("anchor", "")),
                is_control=False,
            )
        )

    for ctrl in payload["controls"]:
        items.append(
            BenchmarkItem(
                item_id=str(ctrl["id"]),
                language=str(ctrl["language"]),
                script=str(ctrl["script"]),
                category=str(ctrl["category"]),
                native=str(ctrl["native"]),
                romanized=str(ctrl["romanized"]),
                english_gloss=str(ctrl["english_gloss"]),
                back_translation=str(ctrl["english_gloss"]),
                cultural_anchor="",
                is_control=True,
            )
        )
    return items


def load_encoder(model_name: str, device: str | None = None) -> Any:
    """Lazy-import and load a local `sentence-transformers` encoder."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Local live reproduction requires `sentence-transformers` (not installed in the "
            "lightweight Streamlit Cloud runtime).\n"
            "Install locally with:\n"
            "    pip install sentence-transformers\n"
            "Or verify the precomputed JSON offline with:\n"
            "    python scripts/reproduce_benchmarks.py --verify-precomputed"
        ) from exc

    kwargs: dict[str, Any] = {}
    if device:
        kwargs["device"] = device
    return SentenceTransformer(model_name, **kwargs)


def run_live_sentence_transformers_audit(
    items: Sequence[BenchmarkItem],
    model_name: str,
    batch_size: int = 32,
    device: str | None = None,
) -> list[TriangleAuditRecord]:
    """
    Execute the complete end-to-end Three-Way Cosine Similarity Triangle and
    Cultural Anchor Repair audit using live `sentence-transformers` embeddings.
    """
    model = load_encoder(model_name, device=device)

    originals = [it.native for it in items]
    english_glosses = [it.english_gloss for it in items]
    back_translations = [it.back_translation for it in items]
    anchored_prompts = [
        f"{it.cultural_anchor} {it.english_gloss}".strip() if it.cultural_anchor else it.english_gloss
        for it in items
    ]

    vecs_orig = l2_normalize(
        model.encode(originals, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True)
    )
    vecs_en = l2_normalize(
        model.encode(english_glosses, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True)
    )
    vecs_back = l2_normalize(
        model.encode(back_translations, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True)
    )
    vecs_anc = l2_normalize(
        model.encode(anchored_prompts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True)
    )

    records: list[TriangleAuditRecord] = []
    for idx, it in enumerate(items):
        metrics = compute_triangle_metrics(
            vec_orig=vecs_orig[idx],
            vec_en=vecs_en[idx],
            vec_back=vecs_back[idx],
            vec_anchored=None if it.is_control else vecs_anc[idx],
        )
        fert = measure_subword_fertility(model.tokenizer, it.native, it.english_gloss)
        records.append(
            TriangleAuditRecord(
                item_id=it.item_id,
                language=it.language,
                script=it.script,
                category=it.category,
                native=it.native,
                romanized=it.romanized,
                english_gloss=it.english_gloss,
                is_control=it.is_control,
                model_name=model_name,
                sim_orig_en=round(metrics["sim_orig_en"], 4),
                sim_orig_back=round(metrics["sim_orig_back"], 4),
                sim_en_back=round(metrics["sim_en_back"], 4),
                triangle_drift=round(metrics["triangle_drift"], 4),
                angular_shift_deg=round(metrics["angular_shift_deg"], 1),
                anchored_sim=round(metrics["anchored_sim"], 4),
                anchored_drift=round(metrics["anchored_drift"], 4),
                anchor_repair_gain_pct=round(metrics["anchor_repair_gain_pct"], 1),
                fertility_ratio=fert,
            )
        )
    return records


def verify_precomputed_json(
    json_path: Path,
    model_key: str = "all-MiniLM-L6-v2",
) -> list[TriangleAuditRecord]:
    """
    Deterministically audit the precomputed JSON file without PyTorch, asserting
    that every stored triangle drift and angular shift matches the equations.
    """
    with json_path.open(encoding="utf-8") as fh:
        payload = json.load(fh)

    if model_key not in payload["models"]:
        available = ", ".join(payload["models"].keys())
        raise KeyError(f"Model key '{model_key}' not in JSON. Available: {available}")

    records: list[TriangleAuditRecord] = []
    combined: list[tuple[dict[str, Any], bool]] = [
        *((c, False) for c in payload["concepts"]),
        *((ctrl, True) for ctrl in payload["controls"]),
    ]

    for entry, is_control in combined:
        m = entry["models"][model_key]
        sim_oe = float(m["sim_orig_en"])
        sim_ob = float(m["sim_orig_back"])
        sim_eb = float(m["sim_en_back"])

        recomputed_drift = 1.0 - (sim_oe + sim_ob) / 2.0
        recomputed_deg = math.degrees(math.acos(float(np.clip(sim_oe, -1.0, 1.0))))
        stored_drift = float(m["triangle_drift"])
        stored_deg = float(m["angular_shift_deg"])

        if abs(recomputed_drift - stored_drift) > 1e-3:
            raise AssertionError(
                f"Drift mismatch for {entry['id']}: stored={stored_drift:.4f}, recomputed={recomputed_drift:.4f}"
            )
        if abs(recomputed_deg - stored_deg) > 0.25:
            raise AssertionError(
                f"Angle mismatch for {entry['id']}: stored={stored_deg:.1f}, recomputed={recomputed_deg:.1f}"
            )

        if not is_control and "hops_anchored" in m and m["hops_anchored"]:
            anchored_drift = float(m["hops_anchored"][-1]["drift"])
            anchored_sim = float(m["hops_anchored"][-1]["cosine_retention"])
            repair_pct = float(m["anchor_repair_gain_pct"])
        else:
            anchored_drift = stored_drift
            anchored_sim = sim_oe
            repair_pct = 0.0

        records.append(
            TriangleAuditRecord(
                item_id=str(entry["id"]),
                language=str(entry["language"]),
                script=str(entry["script"]),
                category=str(entry["category"]),
                native=str(entry["native"]),
                romanized=str(entry["romanized"]),
                english_gloss=str(entry["english_gloss"]),
                is_control=is_control,
                model_name=model_key,
                sim_orig_en=round(sim_oe, 4),
                sim_orig_back=round(sim_ob, 4),
                sim_en_back=round(sim_eb, 4),
                triangle_drift=round(recomputed_drift, 4),
                angular_shift_deg=round(recomputed_deg, 1),
                anchored_sim=round(anchored_sim, 4),
                anchored_drift=round(anchored_drift, 4),
                anchor_repair_gain_pct=round(repair_pct, 1),
                fertility_ratio=float(m["fertility_ratio"]),
            )
        )
    return records


def summarize_records(records: Sequence[TriangleAuditRecord]) -> dict[str, object]:
    """Compute distributional statistics across cultural concepts, controls, languages, and categories."""
    cultural = [r for r in records if not r.is_control]
    controls = [r for r in records if r.is_control]

    def _stats(group: Sequence[TriangleAuditRecord]) -> dict[str, object]:
        if not group:
            return {"n": 0, "mean": 0.0, "std": 0.0, "median": 0.0, "iqr": 0.0, "min": 0.0, "max": 0.0}
        vals = np.array([r.triangle_drift for r in group], dtype=np.float64)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        worst = max(group, key=lambda r: r.triangle_drift)
        return {
            "n": len(group),
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "median": round(float(med), 4),
            "iqr": round(float(q75 - q25), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
            "worst_outlier": f"{worst.romanized} ({worst.language}, {worst.triangle_drift:.4f})",
            "mean_anchor_repair_pct": round(float(np.mean([r.anchor_repair_gain_pct for r in group])), 1),
            "mean_fertility_ratio": round(float(np.mean([r.fertility_ratio for r in group])), 2),
        }

    by_language: dict[str, dict[str, object]] = {}
    for lang in sorted({r.language for r in cultural}):
        by_language[lang] = _stats([r for r in cultural if r.language == lang])

    by_category: dict[str, dict[str, object]] = {}
    for cat in sorted({r.category for r in records}):
        by_category[cat] = _stats([r for r in records if r.category == cat])

    return {
        "cultural": _stats(cultural),
        "controls": _stats(controls),
        "by_language": by_language,
        "by_category": by_category,
    }


def print_audit_report(summary: dict[str, object], model_label: str) -> None:
    """Print a clean, readable benchmark report to stdout."""
    cult: dict[str, Any] = summary["cultural"]  # type: ignore[assignment]
    ctrl: dict[str, Any] = summary["controls"]  # type: ignore[assignment]
    by_lang: dict[str, dict[str, Any]] = summary["by_language"]  # type: ignore[assignment]
    by_cat: dict[str, dict[str, Any]] = summary["by_category"]  # type: ignore[assignment]

    print("=" * 78)
    print(f"  CULTURAL BLIND SPOTS — THREE-WAY COSINE TRIANGLE AUDIT ({model_label})")
    print("=" * 78)
    print(
        f"  Cultural Concepts (n={cult['n']}): "
        f"mean={cult['mean']:.4f} +/- {cult['std']:.4f} | "
        f"median={cult['median']:.4f} (IQR={cult['iqr']:.4f}) | "
        f"range={cult['min']:.4f}..{cult['max']:.4f}"
    )
    print(
        f"  Worst-Case Outlier     : {cult['worst_outlier']}"
    )
    print(
        f"  Mean Anchor Repair     : -{cult['mean_anchor_repair_pct']:.1f}% | "
        f"Mean Token Tax: {cult['mean_fertility_ratio']:.2f}x"
    )
    print(
        f"  Literal Controls (n={ctrl['n']}): "
        f"mean={ctrl['mean']:.4f} +/- {ctrl['std']:.4f} | "
        f"range={ctrl['min']:.4f}..{ctrl['max']:.4f}"
    )

    print("\n  By Indian Language (Cultural Concepts):")
    print(f"    {'Language':<12} {'n':>2}  {'Mean':>6}  {'SD':>6}  {'Median':>6}  {'Repair':>7}  {'Worst Outlier'}")
    for lang, st_dict in by_lang.items():
        print(
            f"    {lang:<12} {st_dict['n']:>2}  {st_dict['mean']:>6.4f}  {st_dict['std']:>6.4f}  "
            f"{st_dict['median']:>6.4f}  -{st_dict['mean_anchor_repair_pct']:>5.1f}%  {st_dict['worst_outlier']}"
        )

    print("\n  By Category:")
    print(f"    {'Category':<30} {'n':>2}  {'Mean':>6}  {'SD':>6}  {'Repair':>7}")
    for cat, st_dict in by_cat.items():
        print(
            f"    {cat:<30} {st_dict['n']:>2}  {st_dict['mean']:>6.4f}  {st_dict['std']:>6.4f}  "
            f"-{st_dict['mean_anchor_repair_pct']:>5.1f}%"
        )
    print("=" * 78)


def export_results(
    records: Sequence[TriangleAuditRecord],
    summary: dict[str, object],
    csv_path: Path | None,
    json_path: Path | None,
) -> None:
    """Write reproduced audit records and summary statistics to CSV and/or JSON."""
    rows = [dataclasses.asdict(r) for r in records]
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"[OK] Saved CSV audit report -> {csv_path}")

    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        out_obj = {"summary": summary, "records": rows}
        json_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] Saved JSON audit report -> {json_path}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for standalone benchmark reproduction."""
    parser = argparse.ArgumentParser(
        description="Reproduce the Cultural Blind Spots Three-Way Cosine Similarity Triangle audit."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to indic_cultural_benchmarks.json (default: data/indic_cultural_benchmarks.json).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="HuggingFace sentence-transformers checkpoint or JSON model key.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Encoding batch size for live sentence-transformers inference (default: 32).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional torch device override (e.g. 'cpu', 'cuda', 'mps').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--verify-precomputed",
        action="store_true",
        help="Verify stored precomputed JSON metrics offline without requiring PyTorch.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional output path for per-item CSV results.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for JSON summary + per-item results.",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args()
    set_deterministic_seed(args.seed)

    if args.verify_precomputed:
        model_key = args.model.removeprefix("sentence-transformers/")
        records = verify_precomputed_json(args.data, model_key=model_key)
        label = f"{model_key} [precomputed verification]"
    else:
        items = load_benchmark_items(args.data)
        records = run_live_sentence_transformers_audit(
            items=items,
            model_name=args.model,
            batch_size=args.batch_size,
            device=args.device,
        )
        label = f"{args.model} [live sentence-transformers]"

    summary = summarize_records(records)
    print_audit_report(summary, model_label=label)
    export_results(records, summary, args.output_csv, args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
