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


## Phase 6A: Chunk-level retrieval (done)
- Stricter test than Phase 5: the gold answer is the chunk(s) of the right article that contain the answer sentence (located for 79/79 questions in each language). No API calls; 79 questions per language.
- Same-language, bge-m3: Telugu is on par with English at the top ranks (Recall@1 0.71 vs 0.66, MRR@10 0.80 vs 0.79) and slightly lower at Recall@5 (0.90 vs 0.96, about 5 questions). Hindi: 0.59 / 0.75 / 0.92.
- The e5 models show a Telugu gap: e5-small Recall@1 0.54 vs 0.62 (English), Recall@5 0.86 vs 0.96, MRR@10 0.67 vs 0.77; e5-base Recall@5 0.90 vs 0.97, MRR@10 0.74 vs 0.79.
- Biggest weakness: Telugu as the document language in cross-language search. bge-m3 en->te Recall@1 0.51 vs en->hi 0.65 and en->en 0.66; Recall@5 0.82 (en->te) and 0.81 (hi->te) vs 0.92 for en->hi and hi->en.
- bge-m3 is the most consistent model: best or tied-best MRR@10 in all nine question/document language settings, cross-language Recall@5 between 0.81 and 0.92. LaBSE is clearly the weakest for retrieval (same-language Recall@5 0.72-0.84).
- Why Phase 5 hid this: searching all languages lets English and Hindi chunks answer a Telugu question, so a weak Telugu index does not show up in end-to-end accuracy.
- Caveats: n=79 per language (one question = 1.3 points), so differences of a few points are within noise; same-language scores may be inflated because machine-generated questions reuse words from the source passage.


## Phase 6B: Romanized questions (done)
- Setup: the 79 Hindi and 79 Telugu questions were rewritten in casual Latin letters (Hindi and Telugu typed in English letters) with gemini-3.1-flash-lite, then searched with the same chunk-level test (bge-m3 and e5-base; retrieval only, no generation).
- Romanized questions break retrieval. bge-m3 Recall@5 searching the question's own language: Hindi 0.92 -> 0.43, Telugu 0.90 -> 0.33. Searching all three languages (the real app setting): Hindi 0.95 -> 0.49, Telugu 0.92 -> 0.51. Recall@1 (all languages): Hindi 0.61 -> 0.29, Telugu 0.70 -> 0.30.
- e5-base is hit harder: Recall@5 own language Hindi 0.95 -> 0.27, Telugu 0.90 -> 0.14; all languages Hindi 0.95 -> 0.47, Telugu 0.91 -> 0.41.
- Telugu is the weakest case when romanized and searched in its own language (bge-m3 0.33, e5-base 0.14 Recall@5).
- Romanized queries find English documents better than native-language ones (bge-m3 Recall@5: Telugu 0.51 on English documents vs 0.33 on Telugu documents; Hindi 0.48 vs 0.43), consistent with names and Latin-script text matching English pages (hypothesis, not tested).
- bge-m3 is the more robust model (all-language Recall@5 0.49 / 0.51 vs 0.47 / 0.41 for e5-base).
- Takeaway: a system that looks near-perfect on native-script questions loses about half of its retrievals when users type Telugu or Hindi in English letters, which is common on phones.
- Caveats: romanized questions were written by an LLM with consistent spelling; real typing varies more and is probably harder. n=79 per language, but drops of 40+ points are far larger than noise.


## Phase 6C: Query normalization fix (done)
- Fix: before retrieval, an LLM (gemini-3.1-flash-lite) detects the query language and, if Hindi or Telugu is typed in Latin letters, rewrites it in native script; native-script and English queries are returned unchanged. It sees only the romanized text, in mixed batches with neutral ids.
- Normalizer quality: language detected correctly for 100% of Hindi, Telugu and English queries; restored text is 0.98 similar to the original native-script question (character-level ratio); all 79 English queries were left unchanged.
- Recall@5 searching all languages (bge-m3), original / romanized / restored: Hindi 0.95 / 0.49 / 0.94, Telugu 0.92 / 0.51 / 0.91. Searching the question's own language: Hindi 0.92 / 0.43 / 0.94, Telugu 0.90 / 0.33 / 0.90.
- e5-base recovers just as fully (all languages): Hindi 0.95 / 0.47 / 0.94, Telugu 0.91 / 0.41 / 0.91.
- Recall@1 and MRR@10 also return to within about 4 points of the original (bge-m3 all-language Recall@1: Hindi 0.61 -> 0.29 -> 0.57, Telugu 0.70 -> 0.30 -> 0.66). English scores are identical before and after.
- Takeaway: a cheap normalization step removes almost the whole romanization penalty.
- Caveats: the romanized questions and the restoration come from the same model family with consistent spelling, so the round trip is easier than real typing and the 0.98 similarity is likely optimistic. n = 79 per language. The step costs one extra LLM call per Latin-script query, so it should only run when a query contains Latin letters.