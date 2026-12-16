import glob

import matplotlib.pyplot as plt
import pandas as pd

from indic_rag.config import ROOT

COLORS = {"en": "#4C78A8", "hi": "#F58518", "te": "#54A24B"}


def main() -> None:
    results = ROOT / "results"
    ret = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(results / "retrieval_*.csv")))])
    ali = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(results / "alignment_*.csv")))])

    same = ret[ret["setting"] == "same-language"]
    wide = same.pivot(index="model", columns="query_lang", values="recall@5")[["en", "hi", "te"]]
    ax = wide.plot(kind="bar", figsize=(8, 5), color=[COLORS[c] for c in wide.columns])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall@5")
    ax.set_xlabel("")
    ax.set_title("Same-language retrieval: question and documents in the same language")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(results / "retrieval_same_language.png", dpi=200)
    plt.close()

    cross = ret[ret["setting"] == "cross-language"].copy()
    cross["direction"] = cross["query_lang"] + " -> " + cross["doc_lang"]
    wide = cross.pivot(index="model", columns="direction", values="recall@5")
    ax = wide.plot(kind="bar", figsize=(10, 5))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall@5")
    ax.set_xlabel("")
    ax.set_title("Cross-language retrieval: question language -> document language")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(results / "retrieval_cross_language.png", dpi=200)
    plt.close()

    wide = ali.pivot(index="model", columns="pair", values="translation_match@1")
    ax = wide.plot(kind="bar", figsize=(8, 5))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("translation match@1")
    ax.set_xlabel("")
    ax.set_title("Does the same question in two languages land at the same spot?")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(results / "embedding_alignment.png", dpi=200)
    plt.close()

    print("Saved 3 charts to", results)


if __name__ == "__main__":
    main()