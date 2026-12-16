"""Turn the reviewed spreadsheet into the final evaluation file."""
import json

import pandas as pd

from indic_rag.config import ROOT
from indic_rag.utils import normalize

LANGS = ["en", "hi", "te"]


def main() -> None:
    eval_dir = ROOT / "data" / "eval"
    generated = json.loads((eval_dir / "qa_generated.json").read_text(encoding="utf-8"))
    gen = {g["qid"]: g for g in generated}
    df = pd.read_csv(eval_dir / "qa_review.csv", encoding="utf-8-sig", dtype=str).fillna("")

    out, kept = [], 0
    for _, r in df.iterrows():
        if r["status"].strip().lower() != "ok":
            continue
        g = gen[r["qid"]]
        kept += 1
        for lang in LANGS:
            out.append(
                {
                    "qid": g["qid"],
                    "topic_id": g["topic_id"],
                    "lang": lang,
                    "question_type": g["type"],
                    "question": normalize(r[f"{lang}_question"]),
                    "answer": normalize(r[f"{lang}_answer"]),
                    "evidence": g["evidence"][lang],
                    "gold_doc_id": g["gold_docs"][lang],
                }
            )

    out_path = eval_dir / "qa.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Kept {kept} of {len(df)} reviewed questions -> {len(out)} evaluation items.")
    if not out:
        raise SystemExit(
            "No rows with status ok. Mark accepted questions ok in "
            f"{eval_dir / 'qa_review.csv'} and save over that file."
        )
    print(pd.DataFrame(out).groupby(["lang", "question_type"]).size())
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()