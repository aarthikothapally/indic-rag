"""Query normalization: convert romanized Hindi/Telugu queries back to native script with an LLM."""
import json
import random

import pandas as pd
from tqdm import tqdm

from indic_rag.config import ROOT
from indic_rag.embeddings import read_jsonl
from indic_rag.generator import Generator

BATCH = 20
SYSTEM = (
    "You are a query normalizer for a search system over English, Hindi and Telugu documents. "
    "For each query, decide its language: 'en' (English), 'hi' (Hindi) or 'te' (Telugu), "
    "including Hindi or Telugu typed in Latin letters. If a query is Hindi or Telugu typed in "
    "Latin letters, rewrite it in the native script of that language (Devanagari for Hindi, "
    "Telugu script for Telugu) with standard spelling, keeping the same words and meaning. "
    "Do NOT translate it. If a query is already English or already in native script, return it "
    "unchanged. Keep numbers, years and English words as they are. Return only JSON."
)


def parse_batch(raw: str, ids: list[str]) -> dict[str, tuple[str, str]] | None:
    try:
        data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        out = {it["id"]: (str(it["lang"]).strip().lower(), str(it["text"]).strip()) for it in data["items"]}
    except Exception:
        return None
    if any(i not in out or not out[i][1] for i in ids):
        return None
    return {i: out[i] for i in ids}


def main() -> None:
    eval_dir = ROOT / "data" / "eval"
    qa = read_jsonl(eval_dir / "qa.jsonl")
    rom = read_jsonl(eval_dir / "qa_romanized.jsonl")

    items = []
    for r in rom:
        items.append({"qid": r["qid"], "lang": r["lang"], "kind": "romanized",
                      "input": r["roman"], "original": r["question"]})
    for r in qa:
        if r["lang"] == "en":
            items.append({"qid": r["qid"], "lang": "en", "kind": "english",
                          "input": r["question"], "original": r["question"]})
    random.Random(42).shuffle(items)
    for k, it in enumerate(items):
        it["id"] = f"n{k:03d}"  # neutral ids: they must not reveal the language

    path = eval_dir / "qa_normalized.jsonl"
    done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    todo = [it for it in items if it["id"] not in done]

    gen = Generator()
    failed = 0
    with path.open("a", encoding="utf-8") as f:
        for start in tqdm(range(0, len(todo), BATCH), desc="batches"):
            batch = todo[start : start + BATCH]
            ids = [it["id"] for it in batch]
            prompt = (
                "Normalize each query below.\n\n"
                + "\n".join(f"{it['id']}\t{it['input']}" for it in batch)
                + '\n\nReturn ONLY JSON: {"items": [{"id": "...", "lang": "en|hi|te", "text": "..."}]} '
                "with every id above."
            )
            try:
                parsed = parse_batch(gen.complete(prompt, SYSTEM), ids)
                if parsed is None:
                    parsed = parse_batch(gen.complete(prompt, SYSTEM, use_cache=False), ids)
            except Exception as exc:
                raise SystemExit(f"\nStopped: {exc}\nProgress is saved. Run the same command again to continue.")
            if parsed is None:
                failed += 1
                print("could not convert one batch; run the command again later")
                continue
            for it in batch:
                detected, restored = parsed[it["id"]]
                f.write(json.dumps({**it, "detected": detected, "restored": restored}, ensure_ascii=False) + "\n")
            f.flush()

    recs = read_jsonl(path)
    rows = [
        {"lang": r["lang"], "input": r["input"], "restored": r["restored"],
         "original": r["original"], "detected": r["detected"]}
        for r in recs if r["kind"] == "romanized"
    ]
    (ROOT / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "restored_samples.csv", index=False, encoding="utf-8-sig")
    print(f"\nDone. {failed} batch(es) failed. {len(recs)} queries normalized.")
    print("Check results\\restored_samples.csv in Excel.")


if __name__ == "__main__":
    main()