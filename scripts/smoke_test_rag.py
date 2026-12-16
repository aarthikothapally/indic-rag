from indic_rag.config import ROOT
from indic_rag.embeddings import read_jsonl
from indic_rag.pipeline import RAGPipeline

LANGS = ["en", "hi", "te"]


def main() -> None:
    qa = read_jsonl(ROOT / "data" / "eval" / "qa.jsonl")
    by_qid: dict[str, dict] = {}
    for r in qa:
        by_qid.setdefault(r["qid"], {})[r["lang"]] = r
    qids = list(by_qid)
    picks = [qids[0], qids[len(qids) // 2]]

    pipe = RAGPipeline()
    for qid in picks:
        for lang in LANGS:
            row = by_qid[qid][lang]
            out = pipe.ask(row["question"])
            found = any(s["topic_id"] == row["topic_id"] for s in out["sources"])
            print("=" * 70)
            print(f"[{lang}] {row['question']}")
            print(f"expected : {row['answer']}")
            print(f"answer   : {out['answer']}")
            print(f"right topic retrieved: {found}")
            for s in out["sources"][:3]:
                print(f"   {s['score']:.2f}  [{s['lang']}] {s['title']}")


if __name__ == "__main__":
    main()