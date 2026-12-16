"""Validate pasted chat responses and build the review spreadsheet."""
import argparse
import json
import re

import pandas as pd

from indic_rag.config import ROOT, load_config
from indic_rag.utils import normalize

LANGS = ["en", "hi", "te"]
EXCERPT_CHARS = 3000  # must match export_prompts.py


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", normalize(text))


def parse_json(raw: str) -> dict:
    start, end = raw.find("{"), raw.rfind("}")
    return json.loads(raw[start : end + 1])


def valid_item(item: dict, docs: dict) -> bool:
    try:
        for field in ("q", "a", "evidence"):
            for lang in LANGS:
                if not str(item[field][lang]).strip():
                    return False
        for lang in LANGS:
            excerpt = squash(docs[lang]["text"][:EXCERPT_CHARS])
            if squash(item["evidence"][lang]) not in excerpt:
                return False
        return True
    except (KeyError, TypeError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite the review sheet")
    args = ap.parse_args()

    eval_dir = ROOT / "data" / "eval"
    review_path = eval_dir / "qa_review.csv"
    if review_path.exists() and not args.force:
        raise SystemExit("qa_review.csv exists. Use --force only if you have not reviewed it yet.")

    cfg = load_config()
    corpus_path = ROOT / cfg["paths"]["processed"] / "corpus.jsonl"
    rows = [json.loads(x) for x in corpus_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    topics: dict[str, dict] = {}
    for r in rows:
        topics.setdefault(r["topic_id"], {})[r["lang"]] = r

    files = sorted((eval_dir / "responses").glob("batch_*.json"))
    if not files:
        raise SystemExit("No response files found in data/eval/responses.")

    generated, dropped, counter = [], 0, {}
    for path in files:
        try:
            items = parse_json(path.read_text(encoding="utf-8"))["items"]
        except Exception as exc:
            print(f"cannot read {path.name}: {exc}")
            continue
        for item in items:
            tid = item.get("topic_id")
            docs = topics.get(tid)
            if not docs or not valid_item(item, docs):
                dropped += 1
                continue
            counter[tid] = counter.get(tid, 0) + 1
            generated.append(
                {
                    "qid": f"{tid}_q{counter[tid]}",
                    "topic_id": tid,
                    "topic_title": docs["en"]["title"],
                    "type": item.get("type", "factoid"),
                    "q": item["q"],
                    "a": item["a"],
                    "evidence": item["evidence"],
                    "gold_docs": {lang: docs[lang]["doc_id"] for lang in LANGS},
                }
            )

    (eval_dir / "qa_generated.json").write_text(
        json.dumps(generated, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    review = [
        {
            "qid": g["qid"],
            "topic": g["topic_title"],
            "type": g["type"],
            "en_question": g["q"]["en"],
            "en_answer": g["a"]["en"],
            "hi_question": g["q"]["hi"],
            "hi_answer": g["a"]["hi"],
            "te_question": g["q"]["te"],
            "te_answer": g["a"]["te"],
            "te_evidence": g["evidence"]["te"],
            "status": "",
            "notes": "",
        }
        for g in generated
    ]
    pd.DataFrame(review).to_csv(review_path, index=False, encoding="utf-8-sig")
    print(f"Read {len(files)} response file(s): {len(generated)} questions kept, {dropped} dropped.")
    print(f"Review sheet: {review_path}")


if __name__ == "__main__":
    main()