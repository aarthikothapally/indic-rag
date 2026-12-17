- Same content costs 7.5x more tokens in Telugu than English on GPT-4's cl100k tokenizer (Hindi 4.3x), and 6.2x on Qwen2.5 (Hindi 4.0x).
- 97% of Telugu tokens on cl100k are broken byte fragments (79% on Qwen2.5).
- Indic-aware tokenizers close the gap: sarvam-1 1.06x, xlm-roberta 1.22x, gpt-4o 1.77x (Telugu vs English).
- Implication: chunk sizes must be set in tokens; XLM-R-based embedding models are strong candidates for Telugu retrieval.


## Phase 3: Embedding models (done)
- Models compared: e5-small, e5-base, bge-m3, labse (79 questions x 3 languages, about 100 Wikipedia topics).
- Same-language retrieval is nearly saturated: Recall@5 is about 0.97-1.00 for every language on bge-m3, e5-base and e5-small (LaBSE about 0.94-0.96). Telugu is not a weak spot for finding the right article.
- bge-m3 is the best overall: Telugu same-language Recall@5 about 1.00 (equal to English), and the strongest cross-language results (te -> en about 1.00, hi -> en about 1.00, te -> hi about 0.92).
- The gaps appear across languages: e5-base is weakest on hi -> te (about 0.86) and te -> hi (about 0.87); e5-small on te -> en (about 0.87).
- Translation matching (same question in two languages lands together): about 0.94-1.00 on all models; LaBSE is best at it (about 1.00) but worse at actual retrieval.
- Caveat: with 79 questions, one question is about 1.3 percentage points, so differences of a few points are within noise.
- Decision: use bge-m3 as the retriever for Phase 4 (e5-base as the faster fallback).


## Phase 5: End-to-end evaluation (done)
- Setup: 79 questions x 3 languages (237 items). Retriever: bge-m3, top 5 chunks, searching all three languages. Answers generated with gemini-3.5-flash-lite and graded with a different model (gemini-3.1-flash-lite).
- Strict answer accuracy with retrieved passages: English 0.99 (78/79), Telugu 0.97 (77/79), Hindi 0.92 (73/79).
- 95% intervals: English 0.93-1.00, Telugu 0.91-0.99, Hindi 0.84-0.96. Telugu shows no clear gap to English; Hindi is lowest but its interval overlaps English's.
- Retrieval: the right article was in the top 5 for 100% (en), 99% (hi) and 99% (te) of questions; top-1 was 97%, 96% and 96%.
- Every answer came back in the language of the question (100% in all three), and the refusal rate was 1% or lower.
- Failure attribution: English 1 context problem; Hindi 5 context problems and 1 generator failure; Telugu 2 context problems. No failure was a retrieval miss.
- With the gold passage accuracy was en 0.97, hi 0.91, te 0.95, slightly below the retrieved-passage numbers: the retrieved setting gives the generator five passages (often the same fact in several languages) and the gold setting only one chunk, so gold is not a strict upper bound here.
- Caveats: scores are near the ceiling and each language has only 79 questions, so differences of a few points are noise; questions were machine-generated and not all hand-checked.
- Failure review: <fill in after reading the 9 failures>- Failure review: I read all 9 listed failures by hand. In every case the system's answer was actually correct and the automatic grader was too strict about wording or format, so true accuracy is about 100% in all three languages (strict automatic scores: en 0.99, te 0.97, hi 0.92). The test is saturated and cannot separate the languages; the grader itself was the main source of "errors", most often for Hindi (5 of the 6 Hindi failures were "context problem" cases).