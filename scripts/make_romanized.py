"""Create romanized (Latin-script) versions of the Hindi and Telugu questions."""
import json
import re

from tqdm import tqdm

from indic_rag.config import ROOT
from indic_rag.embeddings import read_jsonl
from indic_rag.generator import Generator

BATCH = 20
SYSTEM = (
    "You rewrite questions written in Telugu or Hindi script the way native speakers casually "
    "type them on a phone using English (Latin) letters. Keep the same words and meaning; do NOT "
    "translate into English. No diacritics and no scholarly transliteration marks. Spelling may "
    "vary naturally. Keep numbers, years and English words as they are. Return only JSON."
)
INDIC = re.compile(r"[\u0900-\u097f\u0c00-\u0c7f]")


def parse_batch(raw: str, ids: list[str]) -> dict[str, str] | None:
    try:
        data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        out = {it["id"]: str(it["roman"]).strip() for it in data["items"]}
    except Exception:
        return None
    for i in ids:
        if i not in out or not out[i] or INDIC.search(out[i]):
            return None
    return {i: out[i] for i in ids}


def main() -> None:
    qa = read_jsonl(ROOT / "data" / "eval" / "qa.jsonl")
    rows = [r for r in qa if r["lang"] in ("hi", "te")]
    path = ROOT / "data" / "eval" / "qa_romanized.jsonl"
    done = set()
    if path.exists():
        done = {(r["qid"], r["lang"]) for r in read_jsonl(path)}
    todo = [r for r in rows if (r["qid"], r["lang"]) not in done]

    gen = Generator()
    failed = 0
    with path.open("a", encoding="utf-8") as f:
        for start in tqdm(range(0, len(todo), BATCH), desc="batches"):
            batch = todo[start : start + BATCH]
            ids = [f"{r['qid']}|{r['lang']}" for r in batch]
            prompt = (
                "Rewrite each question below in casual Latin letters.\n\n"
                + "\n".join(f"{i}\t{r['question']}" for i, r in zip(ids, batch))
                + '\n\nReturn ONLY JSON: {"items": [{"id": "...", "roman": "..."}]} with every id above.'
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
            for i, r in zip(ids, batch):
                rec = {"qid": r["qid"], "lang": r["lang"], "question": r["question"], "roman": parsed[i]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    print(f"\nDone. {failed} batch(es) failed.")


if __name__ == "__main__":
    main()