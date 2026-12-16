"""Write batch prompt files you can paste into any chat model (no API key needed)."""
import argparse
import json
import random

from indic_rag.config import ROOT, load_config

LANGS = ["en", "hi", "te"]
LANG_NAMES = {"en": "English", "hi": "Hindi", "te": "Telugu"}
EXCERPT_CHARS = 3000

HEAD = """You are building a multilingual question-answering test set.

Below are several topics. Each topic has the same Wikipedia article in English, Hindi and Telugu.

For EACH topic, write __K__ question-answer pairs. Rules:
1. The answer must be explicitly stated in ALL THREE excerpts of that topic.
2. The first question asks for a short fact (a name, number, date, place or short phrase). The second question is a "why" or "how" question whose answer is one sentence.
3. Each question must make sense on its own. Never say "in the text", "in the passage" or "according to the article".
4. Write each question and answer naturally in each language (not word-for-word translation). Keep answers short.
5. For each language, "evidence" must be ONE sentence copied EXACTLY, character for character, from that language's excerpt, and it must contain the answer.
6. If a topic has fewer suitable facts, write fewer pairs for it.
7. Copy each topic_id exactly from the topic header.

Return ONLY valid JSON, with no other text, in exactly this format:
{"items": [{"topic_id": "t0003", "type": "factoid", "q": {"en": "", "hi": "", "te": ""}, "a": {"en": "", "hi": "", "te": ""}, "evidence": {"en": "", "hi": "", "te": ""}}]}
"type" is "factoid", "numeric" or "descriptive".

"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-topics", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--per-topic", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config()
    corpus_path = ROOT / cfg["paths"]["processed"] / "corpus.jsonl"
    rows = [json.loads(x) for x in corpus_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    topics: dict[str, dict] = {}
    for r in rows:
        topics.setdefault(r["topic_id"], {})[r["lang"]] = r
    topic_ids = sorted(t for t, d in topics.items() if set(d) == set(LANGS))
    random.Random(cfg["seed"]).shuffle(topic_ids)
    topic_ids = topic_ids[: args.n_topics]

    prompts_dir = ROOT / "data" / "eval" / "prompts"
    (ROOT / "data" / "eval" / "responses").mkdir(parents=True, exist_ok=True)
    prompts_dir.mkdir(parents=True, exist_ok=True)

    n_batches = 0
    for start in range(0, len(topic_ids), args.batch_size):
        parts = []
        for tid in topic_ids[start : start + args.batch_size]:
            parts.append(f"##### TOPIC {tid} #####")
            for lang in LANGS:
                doc = topics[tid][lang]
                parts.append(
                    f"=== {LANG_NAMES[lang]} excerpt (title: {doc['title']}) ===\n"
                    f"{doc['text'][:EXCERPT_CHARS]}"
                )
        text = HEAD.replace("__K__", str(args.per_topic)) + "\n\n".join(parts) + "\n"
        n_batches += 1
        (prompts_dir / f"batch_{n_batches:02d}.txt").write_text(text, encoding="utf-8")

    print(f"Wrote {n_batches} prompt files to {prompts_dir}")
    print("Save each chat answer as data/eval/responses/batch_XX.json (same number).")


if __name__ == "__main__":
    main()