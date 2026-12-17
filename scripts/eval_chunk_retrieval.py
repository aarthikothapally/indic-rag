"""Chunk-level retrieval: is the chunk containing the answer sentence in the top k? (no API calls)"""
import hashlib
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from indic_rag.config import ROOT
from indic_rag.embeddings import read_jsonl
from indic_rag.utils import normalize

LANGS = ["en", "hi", "te"]
MODELS = ["e5-small", "e5-base", "bge-m3", "labse"]
COLORS = {"en": "#4C78A8", "hi": "#F58518", "te": "#54A24B"}


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", normalize(text))


def load_cached(texts: list[str], tag: str):
    digest = hashlib.md5("\n".join(texts).encode("utf-8")).hexdigest()[:10]
    path = ROOT / "data" / "processed" / "embeddings" / f"{tag}_{digest}.npy"
    return np.load(path) if path.exists() else None


def main() -> None:
    processed = ROOT / "data" / "processed"
    results = ROOT / "results"
    chunks = read_jsonl(processed / "chunks.jsonl")
    queries = read_jsonl(ROOT / "data" / "eval" / "qa.jsonl")
    docs = read_jsonl(processed / "corpus.jsonl")
    topic_doc = {(d["topic_id"], d["lang"]): d["doc_id"] for d in docs}
    evidence = {(q["qid"], q["lang"]): q["evidence"] for q in queries}

    chunk_texts = [c["text"] for c in chunks]
    query_texts = [q["question"] for q in queries]
    squashed = [squash(t) for t in chunk_texts]
    chunk_lang = np.array([c["lang"] for c in chunks])

    chunks_by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        chunks_by_doc.setdefault(c["doc_id"], []).append(i)

    # Gold chunks: the chunks of the right document that contain the evidence sentence
    gold: dict[tuple[str, str], set[int]] = {}
    for q in queries:
        for d_lang in LANGS:
            ev = squash(evidence[(q["qid"], d_lang)])
            doc_id = topic_doc[(q["topic_id"], d_lang)]
            gold[(q["qid"], d_lang)] = {i for i in chunks_by_doc.get(doc_id, []) if ev in squashed[i]}

    print("Share of questions where the answer chunk could be located, by document language:")
    for d_lang in LANGS:
        vals = [bool(v) for (qid, dl), v in gold.items() if dl == d_lang]
        print(f"  {d_lang}: {sum(vals)}/{len(vals)}")

    rows = []
    for name in MODELS:
        C = load_cached(chunk_texts, f"{name}_chunks")
        Q = load_cached(query_texts, f"{name}_queries")
        if C is None or Q is None:
            print(f"skipping {name}: no saved embeddings (run eval_retrieval.py for it first)")
            continue
        for q_lang in LANGS:
            q_idx = [i for i, q in enumerate(queries) if q["lang"] == q_lang]
            for d_lang in LANGS:
                c_idx = np.where(chunk_lang == d_lang)[0]
                sims = Q[q_idx] @ C[c_idx].T
                top = np.argsort(-sims, axis=1)[:, :10]
                ranks = []
                for row, qi in zip(top, q_idx):
                    g = gold[(queries[qi]["qid"], d_lang)]
                    if not g:
                        continue
                    ranked = c_idx[row]
                    hit = [pos for pos, ci in enumerate(ranked) if ci in g]
                    ranks.append(hit[0] + 1 if hit else 999)
                r = np.array(ranks)
                rows.append(
                    {
                        "model": name,
                        "query_lang": q_lang,
                        "doc_lang": d_lang,
                        "recall@1": float(np.mean(r <= 1)),
                        "recall@5": float(np.mean(r <= 5)),
                        "recall@10": float(np.mean(r <= 10)),
                        "mrr@10": float(np.mean(np.where(r <= 10, 1.0 / r, 0.0))),
                        "n": len(r),
                    }
                )

    res = pd.DataFrame(rows)
    res.to_csv(results / "chunk_retrieval.csv", index=False)

    order = [f"{a}->{b}" for a in LANGS for b in LANGS]
    pd.set_option("display.width", 220)
    res["pair"] = res["query_lang"] + "->" + res["doc_lang"]
    for metric in ("recall@1", "recall@5", "mrr@10"):
        table = res.pivot(index="model", columns="pair", values=metric)[order]
        print(f"\n=== Chunk-level {metric} (question language -> document language) ===")
        print(table.reindex([m for m in MODELS if m in table.index]).round(2))

    same = res[res["query_lang"] == res["doc_lang"]]
    wide = same.pivot(index="model", columns="query_lang", values="recall@5")[LANGS]
    ax = wide.reindex([m for m in MODELS if m in wide.index]).plot(
        kind="bar", figsize=(8, 5), color=[COLORS[c] for c in LANGS]
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("chunk Recall@5")
    ax.set_xlabel("")
    ax.set_title("Finding the exact answer chunk, same language")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(results / "chunk_retrieval_same.png", dpi=200)
    plt.close()

    cross = res[res["query_lang"] != res["doc_lang"]]
    wide = cross.pivot(index="model", columns="pair", values="recall@5")
    ax = wide.reindex([m for m in MODELS if m in wide.index]).plot(kind="bar", figsize=(10, 5))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("chunk Recall@5")
    ax.set_xlabel("")
    ax.set_title("Finding the exact answer chunk, across languages")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(results / "chunk_retrieval_cross.png", dpi=200)
    plt.close()
    print("\nSaved chunk_retrieval.csv and two charts to", results)


if __name__ == "__main__":
    main()