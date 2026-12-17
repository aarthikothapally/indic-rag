"""Grade the RAG answers with Gemini: one call per question, covering en, hi and te."""
import json

from tqdm import tqdm

from indic_rag.config import ROOT
from indic_rag.embeddings import read_jsonl
from indic_rag.generator import Generator

LANGS = ["en", "hi", "te"]

JUDGE_SYSTEM = (
    "You are a strict grader of question answering. For each language you get a question, a "
    "reference answer, and two candidate answers (A and B). Decide for each candidate whether "
    "it states the same fact as the reference answer. Ignore wording, language, formatting, "
    "citation markers like [1], and spelling or transliteration differences of names. "
    "Verdict 'correct' means the key fact matches. 'partial' means it is partly right or misses "
    "an important part. 'incorrect' means it is wrong, contradicts the reference, or is empty. "
    "Set refusal to true if the candidate says that the passages do not contain the answer. "
    "Return only JSON."
)


def build_judge_prompt(rows: dict[str, dict]) -> str:
    blocks = []
    for lang in LANGS:
        r = rows[lang]
        blocks.append(
            f"### {lang}\n"
            f"Question: {r['question']}\n"
            f"Reference answer: {r['reference_answer']}\n"
            f"Candidate A: {r['answer_retrieved'] or '(empty)'}\n"
            f"Candidate B: {r['answer_gold'] or '(empty)'}"
        )
    return (
        "\n\n".join(blocks)
        + '\n\nReturn ONLY this JSON, one entry per language (en, hi, te):\n'
        + '{"results": [{"lang": "en", "a": {"verdict": "correct", "refusal": false}, '
        + '"b": {"verdict": "correct", "refusal": false}}]}'
    )


def norm_verdict(v: str) -> str | None:
    v = str(v).lower().strip()
    if v.startswith("corr"):
        return "correct"
    if v.startswith("part"):
        return "partial"
    if v.startswith("inc") or v.startswith("wrong"):
        return "incorrect"
    return None


def parse(raw: str) -> dict | None:
    try:
        data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        parsed = {}
        for item in data["results"]:
            a, b = item["a"], item["b"]
            va, vb = norm_verdict(a["verdict"]), norm_verdict(b["verdict"])
            if va is None or vb is None:
                return None
            parsed[item["lang"]] = {
                "ret_verdict": va,
                "ret_refusal": bool(a.get("refusal", False)),
                "gold_verdict": vb,
                "gold_refusal": bool(b.get("refusal", False)),
            }
        return parsed if set(parsed) == set(LANGS) else None
    except Exception:
        return None


def main() -> None:
    results = ROOT / "results"
    outputs = read_jsonl(results / "rag_outputs.jsonl")
    by_qid: dict[str, dict] = {}
    for r in outputs:
        by_qid.setdefault(r["qid"], {})[r["lang"]] = r
    complete = [q for q, d in by_qid.items() if len(d) == 3]

    judge_path = results / "judgements.jsonl"
    done = set()
    if judge_path.exists():
        done = {r["qid"] for r in read_jsonl(judge_path)}

    gen = Generator()
    failed = 0
    with judge_path.open("a", encoding="utf-8") as f:
        for qid in tqdm([q for q in complete if q not in done], desc="grading"):
            prompt = build_judge_prompt(by_qid[qid])
            try:
                parsed = parse(gen.complete(prompt, JUDGE_SYSTEM))
                if parsed is None:
                    parsed = parse(gen.complete(prompt, JUDGE_SYSTEM, use_cache=False))
            except Exception as exc:
                raise SystemExit(f"\nStopped: {exc}\nProgress is saved. Run the same command again to continue.")
            if parsed is None:
                failed += 1
                print(f"could not parse the grading for {qid}; run again later")
                continue
            for lang, v in parsed.items():
                f.write(json.dumps({"qid": qid, "lang": lang, **v}, ensure_ascii=False) + "\n")
            f.flush()
    print(f"\nDone. {failed} question(s) could not be graded.")


if __name__ == "__main__":
    main()