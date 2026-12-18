# indic-rag: a Telugu / Hindi / English RAG assistant, with a per-language evaluation

A retrieval-augmented question-answering assistant over Wikipedia in **Telugu, Hindi and English**, built to answer one question honestly: *is Telugu worse than English, and where exactly?*

The short answer from this project: with a good multilingual embedding model (bge-m3) and a modern LLM, Telugu answers are as accurate as English on a native-script test, but retrieval is clearly weaker **into Telugu documents across languages**, and **Telugu or Hindi typed in English letters breaks retrieval** (about 0.9 → 0.5 Recall@5) until a cheap normalization step restores it.

![Telugu question typed in English letters](docs/images/demo_romanized.png)

## Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | Tokenizers matter enormously for Telugu. The same content costs **7.5x** the tokens of English on GPT-4's `cl100k` (Hindi 4.3x) and 6.2x on Qwen2.5, but only 1.06x on Sarvam-1 and 1.22x on XLM-R. | `results/tokenization_parallel.png` |
| 2 | **bge-m3** was the most consistent embedding model across languages (best or tied-best MRR@10 in all 9 question/document language settings). | `results/chunk_retrieval_*.png` |
| 3 | End-to-end answer accuracy shows **no clear Telugu gap**: strict accuracy en 0.99, te 0.97, hi 0.92 (95% intervals overlap). I read all 9 failures by hand: every one was a correct answer the automatic grader marked wrong. | `results/rag_accuracy.png` |
| 4 | A stricter test (retrieve the exact chunk containing the answer) exposes a **Telugu weakness**: with bge-m3, searching English → Telugu documents gives Recall@5 0.82 vs 0.92 for English → Hindi. Searching all languages hides this, because English and Hindi chunks can answer a Telugu question. | `results/chunk_retrieval_cross.png` |
| 5 | Telugu or Hindi **typed in English letters** halves retrieval (bge-m3, all languages, Recall@5: Hindi 0.95 → 0.49, Telugu 0.92 → 0.51). An LLM **query-normalization** step that restores native script brings it back to 0.94 / 0.91 and leaves English untouched. | `results/restored_retrieval.png` |

![Romanization penalty and the fix](results/restored_retrieval.png)

## How it works

```
question (Telugu / Hindi / English / typed in English letters)
   |
   v
query normalizer (LLM; only runs when the query has Latin letters only)
   |
   v
bge-m3 embedding -> cosine search over 6623 chunks (about 200 tokens each)
   |
   v
top-5 chunks -> Gemini writes a short answer in the question's language, citing [n]
```

- **Knowledge base:** 114 Wikipedia topics, each in English, Hindi and Telugu (342 parallel articles, each cut to its first 12,000 characters), split into 6,623 sentence-aware chunks measured in tokens.
- **Retriever:** bge-m3, brute-force cosine search (fast enough at this size).
- **Generator:** Gemini (free tier), instructed to answer only from the retrieved passages.

## Evaluation design

- **Test set:** 79 questions about 45 topics, each written in English, Hindi and Telugu (237 items). Questions were drafted by an LLM from the articles, every evidence sentence was verified to exist in all three articles, and the set was spot-checked, but **not every question was hand-reviewed**.
- **Retrieval:** Recall@1/5/10 and MRR@10 at article level and at chunk level (the chunk containing the answer sentence), for all 9 question-language / document-language combinations, on 4 embedding models.
- **End-to-end:** each question answered twice (with retrieved passages and with the gold passage), graded by a *different* LLM than the one that wrote the answers, with Wilson 95% intervals and a failure taxonomy.
- **Robustness:** romanized questions, plus an LLM query-normalization fix.

## Run it yourself

```powershell
git clone https://github.com/aarthikothapally/indic-rag.git
cd indic-rag
uv sync
# put GEMINI_API_KEY in .env (see .env.example), then:
uv run python scripts/build_corpus.py      # download the Wikipedia articles
uv run python scripts/build_chunks.py      # split into chunks
uv run streamlit run app/streamlit_app.py  # demo app
```

To reproduce the experiments, see the scripts in `scripts/` (`tokenization_analysis.py`, `eval_retrieval.py`, `eval_chunk_retrieval.py`, `run_rag_eval.py`, `judge_answers.py`, `analyze_rag.py`, `make_romanized.py`, `normalize_queries.py`, `eval_restored.py`). Results are saved in `results/`, and the evaluation set is in `data/eval/`.

## Limitations

- 79 questions per language: one question is 1.3 percentage points, so gaps of a few points are noise. The large effects (tokenizer cost, romanization) are not.
- The end-to-end test is close to the ceiling, so it cannot separate the languages; the chunk-level test is the more informative one.
- Questions are machine-generated and reuse words from the source, which may inflate same-language retrieval.
- Romanized questions and their restoration come from the same model family with consistent spelling; real users spell more variably, so real-world performance is probably lower.
- Wikipedia only, a small knowledge base, and free-tier LLMs.
- Articles were truncated to their first 12,000 characters, and the test questions were written from the first 3,000 characters of each article, covering 45 of the 114 topics. Retrieval searches all 114 topics, but the questions only probe the beginning of each article, which probably makes retrieval look easier than it would be on questions about later parts.

## Project structure

```
src/indic_rag/   chunker, retriever, generator, normalizer, pipeline
scripts/         data building and every experiment
app/             Streamlit demo
data/eval/       the evaluation set
results/         tables and charts
docs/            progress notes and screenshots
```