import sys, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, '.')

from dataset import INDIAN_CULTURAL_WORDS
from embeddings import EmbeddingEngine
from analysis import analyze_dataset, compute_summary

engine = EmbeddingEngine()
results = analyze_dataset(INDIAN_CULTURAL_WORDS, engine)
summary = compute_summary(results)

out = {"words": [r.to_dict() for r in results], "summary": summary}
with open("words_data.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print("[OK] Saved", len(results), "words to words_data.json")
print("[OK] Avg distortion:", summary["avg_distortion"])
top = summary["worst_words"][0]
print("[OK] Top blind spot:", top["word"], "=", top["distortion_score"])
