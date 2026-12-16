"""Dense retriever over the chunk index (bge-m3, brute-force cosine search)."""
import numpy as np
from sentence_transformers import SentenceTransformer

from indic_rag.config import ROOT, load_config
from indic_rag.embeddings import embed_texts, read_jsonl


class Retriever:
    def __init__(self, repo: str = "BAAI/bge-m3", tag: str = "bge-m3") -> None:
        cfg = load_config()
        processed = ROOT / cfg["paths"]["processed"]
        self.chunks = read_jsonl(processed / "chunks.jsonl")
        docs = {d["doc_id"]: d for d in read_jsonl(processed / "corpus.jsonl")}
        for c in self.chunks:
            doc = docs[c["doc_id"]]
            c["title"], c["url"] = doc["title"], doc["url"]
        self.langs = np.array([c["lang"] for c in self.chunks])
        self.model = SentenceTransformer(repo)
        self.model.max_seq_length = 512
        self.matrix = embed_texts(
            self.model, [c["text"] for c in self.chunks], "", f"{tag}_chunks"
        )

    def search(self, query: str, k: int = 5, doc_lang: str | None = None) -> list[dict]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.matrix @ q
        if doc_lang:
            scores = np.where(self.langs == doc_lang, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]