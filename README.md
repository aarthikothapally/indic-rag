# indic-rag | Telugu, Hindi & English RAG Assistant

> A retrieval-augmented question-answering assistant over Wikipedia in
> Telugu, Hindi and English, built to answer one question honestly:
> is Telugu worse than English, and where exactly?

**💼 [LinkedIn](https://www.linkedin.com/in/YOUR-PROFILE/)** ·
**🐙 [GitHub](https://github.com/aarthikothapally)** ·
**📊 [Results](results/)**

![Telugu question typed in English letters](docs/images/demo_romanized.png)

---

## What this is

A multilingual RAG system plus the evaluation I used to find out where it works
and where it breaks. Features:

1. **Multilingual question answering.** Ask in Telugu, Hindi or English (or Hindi
   and Telugu typed in English letters). Answers come back in the question's
   language, with numbered source passages.
2. **Per-language evaluation.** Tokenizers, four embedding models, chunk-level
   retrieval and end-to-end answer accuracy, each measured separately for every language.
3. **Failure analysis.** Answering each question with retrieved passages and with
   the gold passage, plus hand-reviewed failures, separates retrieval errors from
   generation errors.
4. **A tested fix.** An LLM query-normalization step restores Telugu and Hindi
   typed in English letters (Hindi Recall@5 0.49 → 0.94).
5. **Interactive demo.** A Streamlit app with settings for the search language,
   the number of passages and the normalization step.

---

## Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | Tokenizers matter enormously for Telugu. The same content costs **7.5x** the tokens of English on GPT-4's `cl100k` (Hindi 4.3x) and 6.2x on Qwen2.5, but only 1.06x on Sarvam-1 and 1.22x on XLM-R. | `results/tokenization_parallel.png` |
| 2 | **bge-m3** was the most consistent embedding model across languages (best or tied-best MRR@10 in all 9 question/document language settings). | `results/chunk_retrieval_same.png`, `results/chunk_retrieval_cross.png` |
| 3 | End-to-end answer accuracy shows **no clear Telugu gap**: strict accuracy en 0.99, te 0.97, hi 0.92 (95% intervals overlap). I read the failures by hand: all of them were correct answers that the automatic grader marked wrong. | `results/rag_accuracy.png` |
| 4 | A stricter test (find the exact chunk containing the answer) exposes a **Telugu weakness**: with bge-m3, English → Telugu documents gives Recall@5 0.82 vs 0.92 for English → Hindi. Searching all languages hides this, because English and Hindi chunks can answer a Telugu question. | `results/chunk_retrieval_cross.png` |
| 5 | Telugu or Hindi **typed in English letters** halves retrieval (bge-m3, all languages, Recall@5: Hindi 0.95 → 0.49, Telugu 0.92 → 0.51). An LLM normalization step brings it back to 0.94 / 0.91 and leaves English untouched. | `results/restored_retrieval.png` |

![Romanization penalty and the fix](results/restored_retrieval.png)

![Telugu question in native script](docs/images/demo_telugu.png)

---

## Stack

| Layer | Tools |
|---|---|
| Language | Python 3.12, uv |
| Data | Wikipedia (MediaWiki API): 114 topics × English, Hindi, Telugu (342 articles, 6,623 chunks) |
| Retrieval | bge-m3 via sentence-transformers, brute-force cosine search (NumPy) |
| Generation | Gemini (free API tier), answering only from the retrieved passages |
| Query normalization | LLM step for Hindi/Telugu typed in English letters |
| Evaluation | pandas, matplotlib, Wilson confidence intervals, an LLM judge (a different model from the generator) |
| Demo | Streamlit |

---

## How it works

```
question (Telugu / Hindi / English / typed in English letters)
   |
   v
query normalizer (LLM; runs only when the query has Latin letters only)
   |
   v
bge-m3 embedding -> cosine search over 6,623 chunks (about 200 tokens each)
   |
   v
top-5 chunks -> Gemini writes a short answer in the question's language, citing [n]
```

**Evaluation design**

- **Test set:** 79 questions about 45 topics, each written in English, Hindi and Telugu (237 items). Questions were drafted by an LLM from the articles, every evidence sentence was verified to exist in all three articles, and the set was spot-checked, but **not every question was hand-reviewed**.
- **Retrieval:** Recall@1/5/10 and MRR@10 at article level and chunk level, for all 9 question-language / document-language combinations, on 4 embedding models.
- **End-to-end:** each question answered with retrieved passages and with the gold passage, graded by a different LLM than the one that wrote the answers, with Wilson 95% intervals and a failure taxonomy.
- **Robustness:** romanized questions, plus the query-normalization fix.

---

## Run locally

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/) and a free
[Gemini API key](https://aistudio.google.com/).

```powershell
# 1. Clone the repo and install the dependencies
git clone https://github.com/aarthikothapally/indic-rag.git
cd indic-rag
uv sync

# 2. Add your key (this file is git-ignored)
Copy-Item .env.example .env
# then open .env and fill in GEMINI_API_KEY

# 3. Build the knowledge base (about 10-15 minutes, rate-limited by Wikipedia)
uv run python scripts/build_corpus.py
uv run python scripts/build_chunks.py

# 4. Start the app
uv run streamlit run app/streamlit_app.py
```

Open http://localhost:8501. The first start downloads bge-m3 (about 2 GB) and embeds
the 6,623 chunks once (roughly 10-20 minutes on a laptop CPU, then cached).

To reproduce the experiments, run the scripts in `scripts/`
(`tokenization_analysis.py`, `eval_retrieval.py`, `eval_chunk_retrieval.py`,
`run_rag_eval.py`, `judge_answers.py`, `analyze_rag.py`, `make_romanized.py`,
`normalize_queries.py`, `eval_restored.py`). Results are saved in `results/`, and the
evaluation set is in `data/eval/`.

---

## Limitations

- Articles were truncated to their first 12,000 characters, and the test questions were written from the first 3,000 characters of each article, covering 45 of the 114 topics. Retrieval searches all 114 topics, but the questions only probe the beginning of each article, which probably makes retrieval look easier than it would be on questions about later parts.
- 79 questions per language: one question is 1.3 percentage points, so gaps of a few points are noise. The large effects (tokenizer cost, romanization) are not.
- The end-to-end test is close to the ceiling, so it cannot separate the languages; the chunk-level test is the more informative one.
- Questions are machine-generated and reuse words from the source, which may inflate same-language retrieval.
- Romanized questions and their restoration come from the same model family with consistent spelling; real users spell more variably, so real-world performance is probably lower.
- Wikipedia only, a small knowledge base, and free-tier LLMs.

---

## Repository structure

```
.
├── src/indic_rag/   # chunker, retriever, generator, normalizer, pipeline
├── scripts/         # data building and every experiment
├── app/             # Streamlit demo
├── configs/         # settings and the list of Wikipedia topics
├── data/eval/       # the evaluation set
├── results/         # tables and charts
├── docs/            # progress notes and screenshots
├── tests/           # unit tests
├── pyproject.toml
└── README.md
```

---

## Customizing

- **Topics:** edit `configs/seed_titles.txt`, then rebuild with `build_corpus.py` and `build_chunks.py`.
- **Chunk size:** change `MAX_TOKENS` in `scripts/build_chunks.py`.
- **Answer model:** set `GEMINI_MODEL` in `.env`.
- **Number of passages and search language:** use the sidebar in the app.

---

## Author

**[Aarthi Kothapally]**: [Btech], [KL UNIVERSITY] (2028)

GitHub: [aarthikothapally](https://github.com/aarthikothapally) ·
LinkedIn: [Aarthi Kothapally](https://www.linkedin.com/in/aarthi-kothapally-4aa1b2418/) ·
Email: [aarthi.kothapally20@gmail.com]https://www.linkedin.com/in/aarthi-kothapally-4aa1b2418/