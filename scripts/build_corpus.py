import json
import time
from urllib.parse import quote

import pandas as pd
from tqdm import tqdm

from indic_rag.config import ROOT, load_config
from indic_rag.data.wikipedia import get_article, get_langlink

MIN_CHARS = {"en": 2000, "hi": 1000, "te": 800}


def wiki_url(lang: str, title: str) -> str:
    return f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"


def fetch_topic(seed: str) -> dict | None:
    """Return {lang: (title, text)} only if en, hi and te are all long enough."""
    en = get_article("en", seed)
    if not en or len(en[1]) < MIN_CHARS["en"]:
        return None
    result = {"en": en}
    for lang in ("hi", "te"):
        title = get_langlink(en[0], lang)
        article = get_article(lang, title) if title else None
        if not article or len(article[1]) < MIN_CHARS[lang]:
            return None
        result[lang] = article
        time.sleep(0.2)
    return result


def main() -> None:
    cfg = load_config()
    seeds_path = ROOT / "configs" / "seed_titles.txt"
    seeds = [s.strip() for s in seeds_path.read_text(encoding="utf-8").splitlines() if s.strip()]

    out_dir = ROOT / cfg["paths"]["processed"]
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    topic_no = 0
    for seed in tqdm(seeds, desc="topics"):
        try:
            topic = fetch_topic(seed)
        except Exception as exc:
            print(f"skipped {seed}: {exc}")
            continue
        if topic is None:
            continue
        for lang, (title, text) in topic.items():
            rows.append(
                {
                    "doc_id": f"{lang}_{topic_no:04d}",
                    "topic_id": f"t{topic_no:04d}",
                    "lang": lang,
                    "title": title,
                    "text": text,
                    "url": wiki_url(lang, title),
                    "n_chars": len(text),
                }
            )
        topic_no += 1
        time.sleep(0.2)

    out_path = out_dir / "corpus.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    df = pd.DataFrame(rows)
    print(f"\nKept {topic_no} topics out of {len(seeds)} (in all three languages).")
    print(df.groupby("lang")["n_chars"].agg(["count", "mean", "min", "max"]).round(0))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()