"""
main.py
Entry point for the Cultural Blind Spots -- Indian Language Embedding Analysis pipeline.

Usage:
    python main.py                         # Run with all defaults
    python main.py --hf-token YOUR_TOKEN   # Use HuggingFace token (optional, for higher rate limits)
    python main.py --output my_report.html # Custom output filename
"""

from __future__ import annotations
import argparse
import logging
import sys
import io
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("main")


def check_dependencies():
    """Check that required packages are available and offer to install them."""
    missing = []
    try:
        import numpy  # noqa: F401
    except ImportError:
        missing.append("numpy")
    try:
        import requests  # noqa: F401
    except ImportError:
        missing.append("requests")

    if missing:
        print(f"⚠️  Missing packages: {', '.join(missing)}")
        print(f"   Run: pip install {' '.join(missing)}")

    # sentence-transformers is optional (local backend), so just warn
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        print(
            "ℹ️  sentence-transformers not installed — will try HuggingFace Inference API.\n"
            "   For the fastest local mode: pip install sentence-transformers"
        )

    if missing:
        sys.exit(1)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cultural Blind Spots: Indian Language Embedding Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --hf-token hf_xxxx
  python main.py --output results.html --model all-mpnet-base-v2
        """,
    )
    parser.add_argument(
        "--hf-token",
        default=os.getenv("HF_TOKEN", ""),
        help="HuggingFace API token (optional; improves rate limits). "
             "Can also be set via HF_TOKEN environment variable.",
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="HuggingFace model ID (default: sentence-transformers/all-MiniLM-L6-v2)",
    )
    parser.add_argument(
        "--output",
        default="cultural_blind_spots_dashboard.html",
        help="Output HTML dashboard path (default: cultural_blind_spots_dashboard.html)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size (default: 32)",
    )
    return parser.parse_args()


def main():
    # Reconfigure stdout to UTF-8 so Indian script and emoji print correctly on Windows
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    else:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    print("=" * 65)
    print("  [*]  Cultural Blind Spots -- Indian Language Embedding Analysis")
    print("=" * 65)

    args = parse_args()
    check_dependencies()

    # ── Import project modules ──────────────────────────────────────────────
    from dataset       import INDIAN_CULTURAL_WORDS
    from embeddings    import EmbeddingEngine
    from analysis      import analyze_dataset, compute_summary
    from dashboard_gen import generate_dashboard

    print(f"\n📚 Dataset loaded: {len(INDIAN_CULTURAL_WORDS)} words")

    # ── Initialise embedding engine ─────────────────────────────────────────
    print(f"\n🤖 Initialising embedding engine…")
    engine = EmbeddingEngine(
        model_name=args.model,
        hf_token=args.hf_token or None,
        batch_size=args.batch_size,
    )
    print(f"   Backend selected: {engine.backend}")

    # ── Run analysis ────────────────────────────────────────────────────────
    results = analyze_dataset(INDIAN_CULTURAL_WORDS, engine)

    # ── Compute summary stats ───────────────────────────────────────────────
    summary = compute_summary(results)

    print("\n📊 Summary Statistics")
    print(f"   Total words analysed : {summary['total_words']}")
    print(f"   Average distortion   : {summary['avg_distortion']:.4f}")
    print(f"   Max distortion       : {summary['max_distortion']:.4f}")
    print(f"   Severity counts      : {summary['severity_counts']}")
    print("\n   By Language:")
    for lang, score in summary["by_language"].items():
        bar = "█" * int(score * 30)
        print(f"     {lang:<25} {score:.4f} {bar}")
    print("\n   By Category:")
    for cat, score in summary["by_category"].items():
        bar = "█" * int(score * 30)
        print(f"     {cat:<20} {score:.4f} {bar}")

    print("\n   🔴 Top 5 Worst Blind Spots:")
    for i, w in enumerate(summary["worst_words"][:5], 1):
        print(f"     {i}. {w['word']:<35} distortion={w['distortion_score']:.4f} [{w['severity']}]")

    # ── Generate dashboard ──────────────────────────────────────────────────
    print(f"\n🎨 Generating dashboard…")
    output_path = generate_dashboard(
        results=results,
        summary=summary,
        output_path=args.output,
        model_name=args.model,
    )

    print(f"\n{'='*65}")
    print(f"  ✅ Done! Open the dashboard in your browser:")
    print(f"     {os.path.abspath(output_path)}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
