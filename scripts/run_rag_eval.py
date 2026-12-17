"""Run every eval question through the RAG pipeline, with retrieved and with gold passages."""
import argparse
import json
import re

from tqdm import tqdm

from indic_rag.config import ROOT
from indic_rag.embeddings import read_jsonl
from indic_rag.pipeline import RAGPipeline
from indic_rag.utils import normalize

LANGS = ["en", "hi", "te"]


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", normalize(text))


def gold_passages(row: dict, chunks_by_doc: dict) -> tuple[list[dict], str]:
    """The chunk that contains the evidence sentence (or the sentence itself as a fallback)."""
    chunks = chunks_by_doc.get(row["gold_doc_id"], [])
    evidence = squash(row["evidence"])
    for c in chunks:
        if evidence in squash(c["text"]):
            return [c], "chunk"
    title = chunks[0]["title"] if chunks else ""
    return [{"title": title, "text": row["evidence"]}], "evidence_sentence"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (each in 3 languages)")
    args = ap.parse_args()

    qa = read_jsonl(ROOT / "data" / "eval" / "qa.jsonl")
    by_qid: dict[str, dict] = {}
    for r in qa:
        by_qid.setdefault(r["qid"], {})[r["lang"]] = r
    qids = [q for q, d in by_qid.items() if len(d) == 3][: args.limit]

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    out_path = results / "rag_outputs.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["qid"], r["lang"]) for r in read_jsonl(out_path)}

    pipe = RAGPipeline(k=5)
    chunks_by_doc: dict[str, list] = {}
    for c in pipe.retriever.chunks:
        chunks_by_doc.setdefault(c["doc_id"], []).append(c)

    with out_path.open("a", encoding="utf-8") as f:
        for qid in tqdm(qids, desc="questions"):
            for lang in LANGS:
                if (qid, lang) in done:
                    continue
                row = by_qid[qid][lang]
                try:
                    out = pipe.ask(row["question"])
                    gold, gold_kind = gold_passages(row, chunks_by_doc)
                    answer_gold = pipe.generator.answer(row["question"], gold, lang)
                except Exception as exc:
                    raise SystemExit(f"\nStopped: {exc}\nProgress is saved. Run the same command again to continue.")
                sources = out["sources"]
                rec = {
                    "qid": qid,
                    "topic_id": row["topic_id"],
                    "lang": lang,
                    "lang_detected": out["lang"],
                    "question": row["question"],
                    "reference_answer": row["answer"],
                    "answer_retrieved": out["answer"],
                    "answer_gold": answer_gold,
                    "gold_kind": gold_kind,
                    "topic_hit1": sources[0]["topic_id"] == row["topic_id"],
                    "topic_hit5": any(s["topic_id"] == row["topic_id"] for s in sources),
                    "top_sources": [
                        {"doc_id": s["doc_id"], "lang": s["lang"], "title": s["title"], "score": round(s["score"], 3)}
                        for s in sources
                    ],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()

    print(f"\nDone. Results in {out_path}")


if __name__ == "__main__":
    main()