"""Compare how many tokens different tokenizers need for en / hi / te text."""
import json
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd
import tiktoken
from transformers import AutoTokenizer

from indic_rag.config import ROOT, load_config

LANGS = ["en", "hi", "te"]

TIKTOKEN_MODELS = {
    "gpt-4 (cl100k)": "cl100k_base",
    "gpt-4o (o200k)": "o200k_base",
}
HF_MODELS = {
    "xlm-roberta": "xlm-roberta-base",
    "mbert": "bert-base-multilingual-cased",
    "qwen2.5": "Qwen/Qwen2.5-0.5B",
    "sarvam-1": "sarvamai/sarvam-1",
}


@dataclass
class Tok:
    encode: Callable[[str], list[int]]
    is_fragment: Callable[[int], bool]
    unk_id: int | None = None
    _cache: dict = field(default_factory=dict)

    def fragment(self, token_id: int) -> bool:
        if token_id not in self._cache:
            self._cache[token_id] = self.is_fragment(token_id)
        return self._cache[token_id]


def load_tokenizers() -> dict[str, Tok]:
    toks: dict[str, Tok] = {}

    for name, enc_name in TIKTOKEN_MODELS.items():
        enc = tiktoken.get_encoding(enc_name)

        def is_frag(i: int, enc=enc) -> bool:
            try:
                enc.decode_single_token_bytes(i).decode("utf-8")
                return False
            except UnicodeDecodeError:
                return True

        toks[name] = Tok(lambda t, enc=enc: enc.encode(t, disallowed_special=()), is_frag)

    for name, repo in HF_MODELS.items():
        try:
            hf = AutoTokenizer.from_pretrained(repo)
        except Exception as exc:
            print(f"skipping {name} ({repo}): {str(exc)[:120]}")
            continue

        def is_frag(i: int, hf=hf) -> bool:
            return "\ufffd" in hf.decode([i])

        toks[name] = Tok(
            lambda t, hf=hf: hf.encode(t, add_special_tokens=False),
            is_frag,
            unk_id=hf.unk_token_id,
        )
        print(f"loaded {name}")
    return toks


def measure(tok: Tok, texts: list[str]) -> dict:
    n_tokens = n_words = n_chars = n_frag = n_unk = 0
    for text in texts:
        ids = tok.encode(text)
        n_tokens += len(ids)
        n_words += len(text.split())
        n_chars += len(text)
        n_frag += sum(tok.fragment(i) for i in ids)
        if tok.unk_id is not None:
            n_unk += sum(1 for i in ids if i == tok.unk_id)
    return {
        "tokens_per_word": n_tokens / n_words,
        "tokens_per_char": n_tokens / n_chars,
        "tokens_per_500_words": 500 * n_tokens / n_words,
        "fragment_pct": 100 * n_frag / n_tokens,
        "unk_pct": 100 * n_unk / n_tokens,
    }


def main() -> None:
    cfg = load_config()
    results_dir = ROOT / cfg["paths"]["results"]
    results_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = ROOT / cfg["paths"]["processed"] / "corpus.jsonl"
    corpus = [json.loads(x) for x in corpus_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    texts_by_lang = {lang: [r["text"] for r in corpus if r["lang"] == lang] for lang in LANGS}

    toks = load_tokenizers()

    # 1) Fertility and fragmentation on the Wikipedia corpus
    rows = []
    for name, tok in toks.items():
        for lang in LANGS:
            rows.append({"tokenizer": name, "lang": lang, **measure(tok, texts_by_lang[lang])})
    corpus_df = pd.DataFrame(rows)
    corpus_df.to_csv(results_dir / "tokenization_corpus.csv", index=False)

    # 2) Cost of the SAME question+answer in each language (parallel eval set)
    qa_path = ROOT / cfg["paths"]["eval"] / "qa.jsonl"
    parallel_df = None
    if qa_path.exists():
        qa = [json.loads(x) for x in qa_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        by_qid: dict[str, dict] = {}
        for r in qa:
            by_qid.setdefault(r["qid"], {})[r["lang"]] = r["question"] + " " + r["answer"]
        qids = [q for q, d in by_qid.items() if set(d) == set(LANGS)]
        rows = []
        for name, tok in toks.items():
            avg = {lang: sum(len(tok.encode(by_qid[q][lang])) for q in qids) / len(qids) for lang in LANGS}
            rows.append(
                {
                    "tokenizer": name,
                    "en_tokens": avg["en"],
                    "hi_tokens": avg["hi"],
                    "te_tokens": avg["te"],
                    "hi_vs_en": avg["hi"] / avg["en"],
                    "te_vs_en": avg["te"] / avg["en"],
                }
            )
        parallel_df = pd.DataFrame(rows)
        parallel_df.to_csv(results_dir / "tokenization_parallel.csv", index=False)
    else:
        print("data/eval/qa.jsonl not found: skipping the parallel comparison.")

    pd.set_option("display.width", 200)
    print("\n=== Corpus: tokens per word (lower is better) ===")
    print(corpus_df.pivot(index="tokenizer", columns="lang", values="tokens_per_word").round(2))
    print("\n=== Corpus: % of tokens that are broken byte fragments ===")
    print(corpus_df.pivot(index="tokenizer", columns="lang", values="fragment_pct").round(1))
    print("\n=== Corpus: % unknown tokens ===")
    print(corpus_df.pivot(index="tokenizer", columns="lang", values="unk_pct").round(2))
    if parallel_df is not None:
        print("\n=== Same question+answer, tokens relative to English (1.0 = same as English) ===")
        print(parallel_df.set_index("tokenizer")[["hi_vs_en", "te_vs_en"]].round(2))
    print(f"\nSaved CSV files to {results_dir}")


if __name__ == "__main__":
    main()