"""Compare embedding models on en/hi/te retrieval (all 9 query-language x doc-language settings)."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from indic_rag.config import ROOT, load_config

LANGS = ["en", "hi", "te"]
MODELS = {
    "e5-small": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
    "e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "bge-m3": ("BAAI/bge-m3", "", ""),
    "labse": ("sentence-transformers/LaBSE", "", ""),
}


def read_jsonl(path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def embed(model, texts: list[str], prefix: str, cache_dir, tag: str) -> np.ndarray:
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


def evaluate(name, chunks, queries, C, Q, topic_doc) -> pd.DataFrame:
    chunk_lang = np.array([c["lang"] for c in chunks])
    chunk_doc = np.array([c["doc_id"] for c in chunks])
    rows = []
    for q_lang in LANGS:
        q_idx = [i for i, q in enumerate(queries) if q["lang"] == q_lang]
        for d_lang in LANGS:
            c_idx = np.where(chunk_lang == d_lang)[0]
            sims = Q[q_idx] @ C[c_idx].T
            top = np.argsort(-sims, axis=1)[:, :10]
            ranks = []
            for row, qi in zip(top, q_idx):
                gold = topic_doc[(queries[qi]["topic_id"], d_lang)]
                hits = np.where(chunk_doc[c_idx][row] == gold)[0]
                ranks.append(int(hits[0]) + 1 if len(hits) else None)
            r = np.array([x if x is not None else 999 for x in ranks])
            rows.append(
                {
                    "model": name,
                    "query_lang": q_lang,
                    "doc_lang": d_lang,
                    "setting": "same-language" if q_lang == d_lang else "cross-language",
                    "recall@1": float(np.mean(r <= 1)),
                    "recall@5": float(np.mean(r <= 5)),
                    "recall@10": float(np.mean(r <= 10)),
                    "mrr@10": float(np.mean(np.where(r <= 10, 1.0 / r, 0.0))),
                    "n_questions": len(q_idx),
                }
            )
    return pd.DataFrame(rows)


def alignment(name, queries, Q) -> pd.DataFrame:
    by_qid: dict[str, dict] = {}
    for i, q in enumerate(queries):
        by_qid.setdefault(q["qid"], {})[q["lang"]] = i
    qids = [k for k, v in by_qid.items() if len(v) == 3]
    rows = []
    for a, b in [("en", "hi"), ("en", "te"), ("hi", "te")]:
        A = Q[[by_qid[k][a] for k in qids]]
        B = Q[[by_qid[k][b] for k in qids]]
        sims = A @ B.T
        diag = float(np.mean(np.diag(sims)))
        off = float((sims.sum() - np.trace(sims)) / (sims.size - len(qids)))
        rows.append(
            {
                "model": name,
                "pair": f"{a}-{b}",
                "translation_match@1": float(np.mean(sims.argmax(axis=1) == np.arange(len(qids)))),
                "similarity_gap": diag - off,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["e5-small"], choices=list(MODELS))
    args = ap.parse_args()

    cfg = load_config()
    processed = ROOT / cfg["paths"]["processed"]
    results = ROOT / cfg["paths"]["results"]
    cache_dir = processed / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    chunks = read_jsonl(processed / "chunks.jsonl")
    docs = read_jsonl(processed / "corpus.jsonl")
    queries = read_jsonl(ROOT / cfg["paths"]["eval"] / "qa.jsonl")
    topic_doc = {(d["topic_id"], d["lang"]): d["doc_id"] for d in docs}
    print(f"{len(chunks)} chunks, {len(queries)} questions")

    pd.set_option("display.width", 200)
    for name in args.models:
        repo, q_prefix, p_prefix = MODELS[name]
        print(f"\n##### {name} ({repo})")
        model = SentenceTransformer(repo)
        model.max_seq_length = 512
        C = embed(model, [c["text"] for c in chunks], p_prefix, cache_dir, f"{name}_chunks")
        Q = embed(model, [q["question"] for q in queries], q_prefix, cache_dir, f"{name}_queries")

        res = evaluate(name, chunks, queries, C, Q, topic_doc)
        ali = alignment(name, queries, Q)
        res.to_csv(results / f"retrieval_{name}.csv", index=False)
        ali.to_csv(results / f"alignment_{name}.csv", index=False)

        print("Recall@5 (rows = question language, columns = document language)")
        print(res.pivot(index="query_lang", columns="doc_lang", values="recall@5").round(2))
        print("MRR@10")
        print(res.pivot(index="query_lang", columns="doc_lang", values="mrr@10").round(2))
        print("Translation matching (do equal questions in two languages land together?)")
        print(ali.set_index("pair")[["translation_match@1", "similarity_gap"]].round(2))


if __name__ == "__main__":
    main()