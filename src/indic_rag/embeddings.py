"""Embedding helpers. Uses the same cache as scripts/eval_retrieval.py."""
import hashlib
import json

import numpy as np

from indic_rag.config import ROOT


def read_jsonl(path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def embed_texts(model, texts: list[str], prefix: str, tag: str) -> np.ndarray:
    cache_dir = ROOT / "data" / "processed" / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5("\n".join(texts).encode("utf-8")).hexdigest()[:10]
    cache_file = cache_dir / f"{tag}_{digest}.npy"
    if cache_file.exists():
        return np.load(cache_file)
    vecs = model.encode(
        [prefix + t for t in texts],
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    np.save(cache_file, vecs)
    return vecs