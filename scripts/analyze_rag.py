"""Summarise RAG quality per language and attribute every failure."""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from indic_rag.config import ROOT
from indic_rag.embeddings import read_jsonl

LANGS = ["en", "hi", "te"]
CATS = ["correct", "retrieval miss", "context problem", "generator failure"]
CAT_COLORS = ["#54A24B", "#E45756", "#F2B134", "#9D9D9D"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def right_language(text: str, lang: str) -> bool:
    te = sum("\u0c00" <= c <= "\u0c7f" for c in text)
    hi = sum("\u0900" <= c <= "\u097f" for c in text)
    en = sum(c.isascii() and c.isalpha() for c in text)
    total = te + hi + en
    if total == 0:
        return True
    return {"te": te, "hi": hi, "en": en}[lang] / total >= 0.5


def category(r: pd.Series) -> str:
    if r["ret_verdict"] == "correct":
        return "correct"
    if not r["topic_hit5"]:
        return "retrieval miss"
    if r["gold_verdict"] == "correct":
        return "context problem"
    return "generator failure"


def main() -> None:
    results = ROOT / "results"
    out = pd.DataFrame(read_jsonl(results / "rag_outputs.jsonl"))
    jud = pd.DataFrame(read_jsonl(results / "judgements.jsonl"))
    df = out.merge(jud, on=["qid", "lang"], how="inner")
    df = df[df.groupby("qid")["lang"].transform("nunique") == 3].copy()
    print(f"{len(df)} graded rows ({df['qid'].nunique()} questions x 3 languages)\n")

    df["right_language"] = [right_language(a, lang) for a, lang in zip(df["answer_retrieved"], df["lang"])]
    df["category"] = df.apply(category, axis=1)

    rows = []
    for lang in LANGS:
        d = df[df["lang"] == lang]
        n = len(d)
        k_ret = int((d["ret_verdict"] == "correct").sum())
        k_gold = int((d["gold_verdict"] == "correct").sum())
        lo_r, hi_r = wilson(k_ret, n)
        lo_g, hi_g = wilson(k_gold, n)
        rows.append(
            {
                "lang": lang,
                "n": n,
                "topic_hit@1": d["topic_hit1"].mean(),
                "topic_hit@5": d["topic_hit5"].mean(),
                "acc_retrieved": k_ret / n,
                "acc_retrieved_lo": lo_r,
                "acc_retrieved_hi": hi_r,
                "lenient_retrieved": d["ret_verdict"].isin(["correct", "partial"]).mean(),
                "acc_gold": k_gold / n,
                "acc_gold_lo": lo_g,
                "acc_gold_hi": hi_g,
                "refusal_rate": d["ret_refusal"].mean(),
                "right_language": d["right_language"].mean(),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(results / "rag_summary.csv", index=False)
    df.drop(columns=["top_sources"]).to_csv(results / "rag_rows.csv", index=False, encoding="utf-8-sig")

    cat_counts = pd.crosstab(df["lang"], df["category"]).reindex(index=LANGS, columns=CATS, fill_value=0)
    cat_counts.to_csv(results / "rag_failure_breakdown.csv")

    pd.set_option("display.width", 200)
    print("=== Per-language summary ===")
    print(summary.set_index("lang")[["n", "topic_hit@1", "topic_hit@5", "acc_retrieved", "lenient_retrieved",
                                     "acc_gold", "refusal_rate", "right_language"]].round(2))
    print("\n=== 95% confidence intervals for accuracy (retrieved passages) ===")
    print(summary.set_index("lang")[["acc_retrieved_lo", "acc_retrieved", "acc_retrieved_hi"]].round(2))
    print("\n=== Why answers were not correct (counts) ===")
    print(cat_counts)

    # Chart 1: accuracy with confidence intervals
    x = np.arange(len(LANGS))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 5))
    for offset, col, label, color in [
        (-width / 2, "acc_retrieved", "retrieved passages", "#4C78A8"),
        (width / 2, "acc_gold", "gold passage", "#9ECAE9"),
    ]:
        vals = summary[col].to_numpy()
        lo = summary[col + "_lo"].to_numpy()
        hi = summary[col + "_hi"].to_numpy()
        ax.bar(x + offset, vals, width, yerr=[vals - lo, hi - vals], capsize=4, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(LANGS)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("answer accuracy (strict)")
    ax.set_title("Answer accuracy by question language (95% interval)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(results / "rag_accuracy.png", dpi=200)
    plt.close()

    # Chart 2: why answers failed
    pct = cat_counts.div(cat_counts.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(LANGS))
    for cat, color in zip(CATS, CAT_COLORS):
        ax.bar(LANGS, pct[cat].to_numpy(), bottom=bottom, label=cat, color=color)
        bottom += pct[cat].to_numpy()
    ax.set_ylabel("% of questions")
    ax.set_title("What happened to each question")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.savefig(results / "rag_failure_breakdown.png", dpi=200)
    plt.close()

    # Failures to read by hand (Telugu first)
    fail = df[df["category"] != "correct"].copy()
    fail["first_source"] = [s[0]["title"] + " (" + s[0]["lang"] + ")" for s in fail["top_sources"]]
    fail["lang"] = pd.Categorical(fail["lang"], ["te", "hi", "en"], ordered=True)
    fail = fail.sort_values(["lang", "category"])
    fail[["lang", "qid", "category", "question", "reference_answer", "answer_retrieved",
          "answer_gold", "first_source", "topic_hit5"]].to_csv(
        results / "failures_for_review.csv", index=False, encoding="utf-8-sig"
    )
    print(f"\nSaved charts and tables to {results}  ({len(fail)} failures to review)")


if __name__ == "__main__":
    main()