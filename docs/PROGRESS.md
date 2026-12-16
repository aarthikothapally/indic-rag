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