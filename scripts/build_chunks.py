import json

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer

from indic_rag.chunker import chunk_text
from indic_rag.config import ROOT, load_config

MAX_TOKENS = 200


def main() -> None:
    cfg = load_config()
    processed = ROOT / cfg["paths"]["processed"]
    docs = [
        json.loads(x)
        for x in (processed / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    tok = AutoTokenizer.from_pretrained("xlm-roberta-base")

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    rows = []
    for d in tqdm(docs, desc="docs"):
        for i, chunk in enumerate(chunk_text(d["text"], count, max_tokens=MAX_TOKENS)):
            rows.append(
                {
                    "chunk_id": f"{d['doc_id']}_c{i:02d}",
                    "doc_id": d["doc_id"],
                    "topic_id": d["topic_id"],
                    "lang": d["lang"],
                    "text": chunk,
                    "n_tokens": count(chunk),
                }
            )

    out = processed / "chunks.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = pd.DataFrame(rows)
    print(f"\nWrote {len(df)} chunks to {out}")
    print(df.groupby("lang")["n_tokens"].agg(["count", "mean", "max"]).round(0))


if __name__ == "__main__":
    main()