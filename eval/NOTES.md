# Eval notes — Phase 2 retrieval experiments

Every Phase 2 variant is scored with `uv run rag eval [--set key=value]` against [golden.yaml](golden.yaml) and compared with the baseline below. The result JSON for each run is committed in [results/](results/). Each JSON's `config` block records the settings that produced it.

## Comparison rule

- **vs baseline:** yes/no per metric. "Yes" means the variant scored better than the baseline. "Tie" means it scored the same.
- **Phase 1 targets** (plan D-13): hit@4 ≥ 80%, citation validity ≥ 90%, refusal ≥ 80% (4/5). A variant that misses any target cannot become the default (Phase 2 anti-gate).
- **Noise:** the golden set has 25 in-scope and 5 out-of-scope questions. One in-scope item moves hit@4 by 4 points, and one out-of-scope item moves refusal by 20 points. Read a 4-point change as one question, not a trend.
- **Latency** is recorded but is not a pass/fail target. Run-to-run variance on the target laptop is large (see the baseline note).

## Results

| Variant | Result file | hit@4 | Citation validity | Refusal | p50 / p95 latency | Beats baseline? | Phase 1 targets |
|---|---|---|---|---|---|---|---|
| Baseline (`retrieval=vector`, threshold 0.55) | [20261130-152135-5629c190.json](results/20261130-152135-5629c190.json) | 88% (22/25) | 100% | 100% (5/5) | 21.1 s / 34.9 s | — | pass |
| Hybrid (`retrieval=hybrid`, 20 candidates, RRF k=60) | [20261130-160421-5d8e88e9.json](results/20261130-160421-5d8e88e9.json) | 100% (25/25) | 100% | 100% (5/5) | 19.3 s / 30.0 s | hit@4 yes · citation tie · refusal tie | pass |
| Hybrid, re-run after the M2.1 review (best vector hit always kept) | [20261130-165030-5d8e88e9.json](results/20261130-165030-5d8e88e9.json) | 100% (25/25) | 100% | 100% (5/5) | 20.6 s / 67.2 s | hit@4 yes · citation tie · refusal tie | pass |

## Baseline detail (2026-11-30, `main` at 5ea63e6)

- **hit@4 misses (3):** "What beam size was used for decoding?" (expected p. 8), "How many documents are in the Wikipedia index?" (p. 4), "What accuracy does RAG reach on NQ when the answer is in no retrieved document?" (p. 6).
- **In-scope questions answered NOT_FOUND (4):** the three misses above, plus "What label smoothing value was used during training?" (a p. 8 chunk was retrieved, but not the one holding the value). All four passed the gate (top cosine 0.64–0.77), so the model declined: the context did not contain the answer. These are the exact-term questions the hybrid (BM25) experiment targets. (Corrected 2026-11-30: an earlier version of this note said the gate refused them. Their sub-second latency comes from the model emitting only the NOT_FOUND token.)
- **Latency:** p50 21.1 s is about 5× the 4.4 s p50 of the 2026-11-29 run at threshold 0.60, with the same model and settings apart from the threshold. Treat latency comparisons as rough unless both runs are made back to back.

## Hybrid detail (2026-11-30)

- **What changed:** all four baseline NOT_FOUND questions became ANSWERED, and every hit@4 miss became a hit. No other question changed status or hit.
  - Label smoothing: BM25 added the second p. 8 chunk with the value; cited p. 8.
  - Beam size: p. 8 entered the top 4 (retrieved 9, 10, 8, 7); cited **p. 10**, not the expected p. 8. The citation is valid (p. 10 was in context), but it may be the parsing section's beam size. Check the answer text before counting this as a correct answer.
  - Wikipedia index size: p. 4 ranked first; cited p. 4.
  - NQ accuracy with no retrieved answer: p. 6 entered the top 4; cited p. 6.
- **Confound checked:** Chroma's HNSW search returned the same top 4 at k=4, k=20 and by exact cosine over every chunk, so the gain comes from BM25, not from asking the vector store for more candidates.
- **Latency:** p50 19.3 s vs 21.1 s, measured 40 minutes apart; no measurable cost from BM25 (it runs in-process in milliseconds).
- **Verdict:** beats the baseline on hit@4 (+12 points, 3 questions), ties on citation validity and refusal, and passes every Phase 1 target. Made the default at the M2.1 checkpoint (2026-11-30, plan D-18).

## Hybrid re-run after the M2.1 review (2026-11-30)

- **Change under test:** `core.retrieval.hybrid_top_k` now keeps the best vector hit in the top-k, so the gate sees the same best cosine as in vector mode.
- **Effect:** 2 of 30 questions changed only their 4th retrieved chunk (Wikipedia index size: p. 18 → p. 17; sourdough, out of scope: p. 6 → p. 3). No status or cited page changed. Metrics are identical.
- **Latency:** p95 67.2 s is one slow answer; p50 20.6 s is in line with the other runs today.
- The result file name shares its hash with the first hybrid run because the config is identical; the timestamp tells them apart.

## Golden set v2 (2026-11-30, Task 22)

v1 reached 25/25 hit@4 with hybrid, leaving no headroom. v2 adds 14 in-scope questions (paraphrased wording and details stated once in long sections) and 2 near-domain out-of-scope questions (GPT-3, RoBERTa; neither paper mentions them): 39 in-scope and 7 out-of-scope in total. v1 rows above are history and are not comparable with v2 rows.

**Extra diagnostic: "cites an expected page".** Citation validity only checks that cited pages were in context. This column counts ANSWERED in-scope questions whose citations include an expected page. It is computed from the result JSON's `cited_pages` and `expected_pages`, and is not part of `rag eval`.

| Variant | Result file | hit@4 | Citation validity | Refusal | Cites an expected page | p50 / p95 latency | Beats v2 baseline? | Phase 1 targets |
|---|---|---|---|---|---|---|---|---|
| v2 baseline (D-18: hybrid, chunk 400) | [20261130-180043-5d8e88e9.json](results/20261130-180043-5d8e88e9.json) | 100% (39/39) | 97% | 100% (7/7) | 36/38 | 15.9 s / 30.6 s | — | pass |
| Chunk 250, overlap 40 (hybrid) | [20261130-180944-01ef8fd9.json](results/20261130-180944-01ef8fd9.json) | 100% (39/39) | 100% | 100% (7/7) | 35/36 | 10.3 s / 14.2 s | hit@4 tie · citation yes · refusal tie · answered no (36 vs 38) · latency yes | pass |

**v2 baseline detail:**
- **Retrieval still has no headroom:** hybrid found an expected page in the top 4 for all 14 new questions too.
- **UNVERIFIED (1):** "What exponential decay rate for the second-moment estimates…" (p. 7 retrieved; the answer had no citation).
- **Cited a non-expected page (2):** beam size (cited p. 10, expected p. 8; also seen on v1) and "2016 index on 2016 world leaders" (cited p. 7, expected p. 8).
- **Near-domain refusals:** both GPT-3 and RoBERTa questions came back NOT_FOUND.

**Chunk 250 detail (Task 23):**
- **Lost (3 in-scope questions now NOT_FOUND, all with the right page retrieved):** WMT 2014 English-German sentence pairs, the shared source-target vocabulary size, and the names of the two RAG-Sequence decoding procedures. Smaller chunks split the sentence holding the answer from its context, so the model declined.
- **Gained (3):** the beta-two question went from UNVERIFIED to ANSWERED on p. 7; beam size and "2016 index" now cite the expected page.
- **Changed for the worse (1):** BART-large parameter count still ANSWERED, but now cites a page other than the expected p. 3.
- **Latency:** p50 10.3 s vs 15.9 s and p95 14.2 s vs 30.6 s, run 9 minutes apart: a shorter prompt (4 × 250 vs 4 × 400 tokens) is a real cost saving on the 4 GB GPU.
- **Verdict:** passes every Phase 1 target and is faster, but answers 2 fewer answerable questions. Phase 1 metrics do not count a refusal of an answerable question, so this regression is visible only in the "answered" and "cites an expected page" columns. Decided at the Phase 2 exit checkpoint (2026-11-30): **keep 400** (D-06 unchanged); losing answerable questions outweighs the latency gain.

## Chinese subset and `bge-m3` (2026-11-30, Phase 3 Task 29)

`eval/golden-zh.yaml`: 18 in-scope Chinese questions over two public PDFs (a CCL 2024 RAG survey with a Chinese body and English citations, and the 2017 State Council AI development plan) and 4 out-of-scope questions. `bge-m3` runs on the CPU (`RAG_EMBED_ON_CPU=true`, Task 27); all runs use hybrid retrieval (D-18) and the CJK-aware tokeniser and chunker (Task 28).

**Chinese subset, threshold sweep:**

| Variant | Result file | hit@4 | Citation validity | Refusal | Cites an expected page | p50 / p95 |
|---|---|---|---|---|---|---|
| `bge-m3` @ 0.40 | [20261130-224938-779e4589.json](results/20261130-224938-779e4589.json) | 94% (17/18) | 100% | 100% (4/4) | **16/18** | 23.1 s / 41.0 s |
| `bge-m3` @ 0.45 | [20261130-225443-6f9bab38.json](results/20261130-225443-6f9bab38.json) | 94% | 100% | 100% | 15/18 | 4.7 s / 56.0 s |
| `bge-m3` @ 0.50 | [20261130-225947-c5b5b465.json](results/20261130-225947-c5b5b465.json) | 94% | 100% | 100% | 15/18 | 5.2 s / 27.0 s |
| `bge-m3` @ 0.55 | [20261130-230210-01c4eac8.json](results/20261130-230210-01c4eac8.json) | 94% | 100% | 100% | 13/18 | 4.7 s / 14.1 s |
| `nomic-embed-text` @ 0.55 (control) | [20261130-231128-5d8e88e9.json](results/20261130-231128-5d8e88e9.json) | 94% | **87%** (misses target) | 100% | 11/18 | 18.7 s / 38.7 s |

- **Plan gate met:** `bge-m3` meets every Phase 1 target on the Chinese subset. `nomic-embed-text` does not (citation validity 87%, two UNVERIFIED answers), as the Task 27 spike predicted.
- **Threshold 0.40 for `bge-m3`:** lowering the gate answers more questions (13 → 16 citing an expected page) with refusal still 4/4. Unrelated pairs scored at most 0.33 in the spike, so 0.40 keeps a margin. The lower p50 at 0.45–0.55 is refusals returning without an LLM call, not faster answers.
- **Misses at 0.40:** "这篇综述的作者来自哪所大学" (page 1 retrieved; the model declined), and "规划的总体部署" (the heading is at the foot of p. 6, the four phrases on p. 7; p. 7 was never retrieved, and the answer cited p. 6).
- Hit@4 is 94% for every variant: hybrid BM25 with CJK bigrams finds the pages even when the embedder cannot rank them.

**English golden set v2 with `bge-m3` @ 0.40 vs the D-18 default:**

| Variant | Result file | hit@4 | Citation validity | Refusal | Answered | Cites an expected page | p50 / p95 |
|---|---|---|---|---|---|---|---|
| v2 baseline (`nomic-embed-text` @ 0.55) | [20261130-180043-5d8e88e9.json](results/20261130-180043-5d8e88e9.json) | 100% | 97% | 100% (7/7) | 38/39 | 36 | 15.9 s / 30.6 s |
| `bge-m3` @ 0.40 (CPU) | [20261130-233524-779e4589.json](results/20261130-233524-779e4589.json) | 100% | **100%** | 100% (7/7) | **39/39** | **38** | 24.3 s / 38.5 s |

- **Verdict:** `bge-m3` ties or beats the baseline on every quality measure and misses no Phase 1 target. It costs about 8 s more at p50 (CPU embedding, plus contention with the partly CPU-resident LLM) and makes ingest about 4× slower.
