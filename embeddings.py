"""
embeddings.py
Extracts embedding vectors using sentence-transformers (local, free, no API key needed).
Falls back to Hugging Face Inference API if local library is unavailable.
"""

from __future__ import annotations
import sys
import time
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Strategy 1: Local sentence-transformers (preferred) ──────────────────────
def _load_local_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Load a local sentence-transformers model."""
    try:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading local model: {model_name}")
        model = SentenceTransformer(model_name)
        logger.info("Local model loaded successfully.")
        return model
    except ImportError:
        logger.warning("sentence-transformers not installed.")
        return None
    except Exception as e:
        logger.warning(f"Could not load local model: {e}")
        return None


# ─── Strategy 2: HuggingFace Inference API (free tier, no billing) ───────────
def _embed_via_hf_api(
    texts: list[str],
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
    hf_token: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Call the HuggingFace Inference API for embeddings."""
    try:
        import requests

        headers = {"Content-Type": "application/json"}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"

        url = f"https://router.huggingface.co/hf-inference/models/{model_id}/pipeline/feature-extraction"
        payload = {"inputs": texts, "options": {"wait_for_model": True}}

        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()

        # HF returns shape [n_texts, seq_len, hidden_dim] — mean-pool over seq_len
        arr = np.array(data)
        if arr.ndim == 3:
            arr = arr.mean(axis=1)
        return arr.astype(np.float32)

    except Exception as e:
        logger.warning(f"HuggingFace API call failed: {e}")
        return None


# ─── Public EmbeddingEngine class ─────────────────────────────────────────────
class EmbeddingEngine:
    """
    Unified embedding engine.
    Tries local sentence-transformers first, falls back to HF Inference API,
    and finally falls back to random vectors (for demo/testing only).
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        hf_token: Optional[str] = None,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.hf_token = hf_token
        self.batch_size = batch_size
        self._local_model = None
        self._backend = "unknown"
        self._cache: dict[str, np.ndarray] = {}

        self._init_backend()

    def _init_backend(self):
        """Detect and initialise the best available backend."""
        model = _load_local_model(self.model_name)
        if model is not None:
            self._local_model = model
            self._backend = "local"
            print("[OK] Backend: local sentence-transformers")
            return

        # Test HF API reachability only when a token is explicitly supplied
        if self.hf_token:
            test = _embed_via_hf_api(["hello"], self.model_name, self.hf_token)
            if test is not None:
                self._backend = "hf_api"
                print("[OK] Backend: Hugging Face Inference API")
                return

        # Absolute fallback — random unit vectors (for demo only)
        self._backend = "random"
        print(
            "[WARN] No embedding backend available. "
            "Using random vectors - results will NOT be meaningful.\n"
            "Install sentence-transformers: pip install sentence-transformers"
        )

    @property
    def backend(self) -> str:
        return self._backend

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts, returning a (n, dim) float32 numpy array.
        Results are cached to avoid redundant API calls.
        """
        if not texts:
            return np.array([])

        # Split into cached and uncached
        uncached = [t for t in texts if t not in self._cache]

        if uncached:
            vectors = self._embed_uncached(uncached)
            for text, vec in zip(uncached, vectors):
                self._cache[text] = vec

        return np.stack([self._cache[t] for t in texts], axis=0)

    def embed_single(self, text: str) -> np.ndarray:
        """Convenience method for a single string."""
        return self.embed([text])[0]

    def _embed_uncached(self, texts: list[str]) -> np.ndarray:
        """Core embedding logic — dispatches to the appropriate backend."""
        if self._backend == "local":
            return self._local_model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=len(texts) > 10,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

        elif self._backend == "hf_api":
            results = []
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                vecs = None
                for attempt in range(3):
                    vecs = _embed_via_hf_api(batch, self.model_name, self.hf_token)
                    if vecs is not None:
                        break
                    wait = 2 ** attempt
                    logger.warning(f"Retrying in {wait}s… (attempt {attempt+1}/3)")
                    time.sleep(wait)

                if vecs is None:
                    # Fallback to random for this batch
                    vecs = np.random.randn(len(batch), 384).astype(np.float32)

                # L2-normalise
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                vecs = vecs / np.maximum(norms, 1e-8)
                results.append(vecs)

            return np.vstack(results)

        else:  # random fallback
            dim = 384
            vecs = np.random.randn(len(texts), dim).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / np.maximum(norms, 1e-8)

    def dim(self) -> int:
        """Return embedding dimensionality."""
        test = self.embed(["test"])
        return test.shape[1]
