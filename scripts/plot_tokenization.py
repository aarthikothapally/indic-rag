import matplotlib.pyplot as plt
import pandas as pd

from indic_rag.config import ROOT

COLORS = {"en": "#4C78A8", "hi": "#F58518", "te": "#54A24B"}


def main() -> None:
    results = ROOT / "results"
    corpus = pd.read_csv(results / "tokenization_corpus.csv")

    wide = corpus.pivot(index="tokenizer", columns="lang", values="tokens_per_word")[["en", "hi", "te"]]
    ax = wide.plot(kind="bar", figsize=(9, 5), color=[COLORS[c] for c in wide.columns])
    ax.set_ylabel("tokens per word (lower is better)")
    ax.set_xlabel("")
    ax.set_title("Tokenizer cost by language (Wikipedia corpus)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(results / "tokenization_fertility.png", dpi=200)
    plt.close()

    parallel_path = results / "tokenization_parallel.csv"
    if parallel_path.exists():
        par = pd.read_csv(parallel_path).set_index("tokenizer")[["hi_vs_en", "te_vs_en"]]
        ax = par.plot(kind="bar", figsize=(9, 5), color=[COLORS["hi"], COLORS["te"]])
        ax.axhline(1.0, color="grey", linestyle="--", linewidth=1)
        ax.set_ylabel("tokens relative to English (same content)")
        ax.set_xlabel("")
        ax.set_title("Cost of identical questions and answers vs English")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(results / "tokenization_parallel.png", dpi=200)
        plt.close()

    print("Saved charts to", results)


if __name__ == "__main__":
    main()