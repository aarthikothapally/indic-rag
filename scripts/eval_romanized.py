"""Retrieval with romanized (Latin-script) Hindi/Telugu questions vs the original script."""
import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from indic_rag.config import ROOT
from indic_rag.embeddings import embed_texts, read_jsonl
from indic_rag.utils import normalize

LANGS = ["en", "hi", "te"]
MODELS = {
    "e5-small": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
    "e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "bge-m3": ("BAAI/bge-m3", "", ""),
}
TARGETS = ["same", "en", "any"]


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", normalize(text))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["bge-m3", "e5-base"], choices=list(MODELS))
    args = ap.parse_args()

    processed = ROOT / "data" / "processed"
    results = ROOT / "results"
    chunks = read_jsonl(processed / "chunks.jsonl")
    docs = read_jsonl(processed / "corpus.jsonl")
    qa = read_jsonl(ROOT / "data" / "eval" / "qa.jsonl")
    rom = read_jsonl(ROOT / "data" / "eval" / "qa_romanized.jsonl")

    topic_doc = {(d["topic_id"], d["lang"]): d["doc_id"] for d in docs}
    topic_of = {r["qid"]: r["topic_id"] for r in qa}
    evidence = {(r["qid"], r["lang"]): r["evidence"] for r in qa}
    squashed = [squash(c["text"]) for c in chunks]
    chunk_lang = np.array([c["lang"] for c in chunks])
    by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c["doc_id"], []).append(i)

    gold: dict[tuple[str, str], set[int]] = {}
    for qid, topic in topic_of.items():
        for lang in LANGS:
            ev = squash(evidence[(qid, lang)])
            doc_id = topic_doc[(topic, lang)]
            gold[(qid, lang)] = {i for i in by_doc.get(doc_id, []) if ev in squashed[i]}

    rows = []
    for name in args.models:
        repo, q_prefix, p_prefix = MODELS[name]
        print(f"\n##### {name}")
        model = SentenceTransformer(repo)
        model.max_seq_length = 512
        C = embed_texts(model, [c["text"] for c in chunks], p_prefix, f"{name}_chunks")

        for variant, field in (("original", "question"), ("romanized", "roman")):
            Q = model.encode(
                [q_prefix + r[field] for r in rom],
                batch_size=16,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for lang in ("hi", "te"):
                idx = [i for i, r in enumerate(rom) if r["lang"] == lang]
                for target in TARGETS:
                    ranks = []
                    for i in idx:
                        qid = rom[i]["qid"]
                        if target == "same":
                            g = gold[(qid, lang)]
                            cand = np.where(chunk_lang == lang)[0]
                        elif target == "en":
                            g = gold[(qid, "en")]
                            cand = np.where(chunk_lang == "en")[0]
                        else:
                            g = set().union(*(gold[(qid, lg)] for lg in LANGS))
                            cand = np.arange(len(chunks))
                        if not g:
                            continue
                        sims = C[cand] @ Q[i]
                        top = cand[np.argsort(-sims)[:10]]
                        pos = [p for p, ci in enumerate(top) if ci in g]
                        ranks.append(pos[0] + 1 if pos else 999)
                    rk = np.array(ranks)
                    rows.append(
                        {
                            "model": name,
                            "lang": lang,
                            "variant": variant,
                            "target": target,
                            "n": len(rk),
                            "recall@1": float(np.mean(rk <= 1)),
                            "recall@5": float(np.mean(rk <= 5)),
                            "mrr@10": float(np.mean(np.where(rk <= 10, 1.0 / rk, 0.0))),
                        }
                    )

    res = pd.DataFrame(rows)
    res.to_csv(results / "romanized_retrieval.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nTargets: same = documents in the question's own language, en = English documents,")
    print("any = all three languages (the answer chunk in any of them, like the real app)")
    for metric in ("recall@1", "recall@5", "mrr@10"):
        table = res.pivot_table(index=["model", "lang", "variant"], columns="target", values=metric)[TARGETS]
        print(f"\n=== {metric} ===")
        print(table.round(2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, target, title in zip(
        axes, ["same", "any"], ["Search the question's own language", "Search all languages"]
    ):
        sub = res[res["target"] == target]
        wide = sub.pivot_table(index=["model", "lang"], columns="variant", values="recall@5")[
            ["original", "romanized"]
        ]
        wide.plot(kind="bar", ax=ax, color=["#4C78A8", "#E45756"])
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", labelrotation=30)
    axes[0].set_ylabel("chunk Recall@5")
    plt.tight_layout()
    plt.savefig(results / "romanized_retrieval.png", dpi=200)
    plt.close()
    print("\nSaved romanized_retrieval.csv and romanized_retrieval.png to", results)


if __name__ == "__main__":
    main()