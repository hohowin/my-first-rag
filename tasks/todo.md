# Tasks — my-first-rag Phases 1–3

Builds the local "Chat with Your PDFs" RAG described in [docs/prd.md](../docs/prd.md). The architecture follows [docs/architecture.md](../docs/architecture.md); milestones M1.1–M1.5 come from [docs/plan.md](../docs/plan.md). Tasks are vertical slices in dependency order:

1. Phase 0 spike: the riskiest assumption (does `qwen3:4b-instruct` cite pages on 4 GB VRAM?) goes first.
2. Walking skeleton: CLI ingest and ask.
3. Grounding.
4. Hardening.
5. Streamlit with Playwright E2E.
6. Eval, observability, and CI.

Every feature task is test-first (CLAUDE.md §2). `src/rag/core/` never does I/O.

**Verification commands** (from D-09 / plan; PROJECT.md "Commands" is filled in by Task 1):
- Lint: `uv run ruff check .` · Types: `uv run mypy` · Boundaries: `uv run lint-imports`
- Unit: `uv run pytest -m "not integration and not ollama"` · Integration: `uv run pytest -m integration` · Real model: `uv run pytest -m ollama`
- E2E: `uv run pytest tests/e2e/<spec>.py` (pytest-playwright, Python, the equivalent of `npx playwright test`)

---

## Phase 0 — Spike

## Task 0: Model spike on target laptop

**Description:** Install Ollama, pull `qwen3:4b-instruct` and `nomic-embed-text`, and run a throwaway prompt (in the scratchpad, not committed) with 4 `<context page="N">` passages, 5 times. Measure tokens/s, citation compliance, and the cosine score range for related vs unrelated sentences. Record the results.

**Acceptance criteria:**
- [x] `ollama ps` shows `qwen3:4b-instruct` mostly on GPU, with eval rate at least 10 tok/s.
- [x] `docs/spike-notes.md` records citation compliance (x/5), tok/s, the score range, and a keep/switch model decision.
- [x] If compliance is < 3/5, D-04 is re-opened before Task 5. (N/A: 5/5)

**Verification:**
- [x] `ollama list` shows both models.
- [x] `docs/spike-notes.md` exists and has all four results.

**Dependencies:** None

**Files likely touched:**
- `docs/spike-notes.md`

**Size:** XS

---

## Phase 1 — M1.1 Walking skeleton

## Task 1: Project scaffold and quality gates

**Description:** Create the `pyproject.toml` (Python 3.12, `uv`) with the runtime and dev dependencies from D-09, plus the `src/rag/{core,services,adapters,entrypoints}` package skeleton, `config.py` (pydantic-settings `Settings` with every tunable from the PRD and defaults), and an empty `bootstrap.py`. Configure:
- `ruff` (with `TID251` banning I/O libraries in `rag.core`)
- `mypy --strict`
- `pytest` markers (`integration`, `ollama`)
- an `import-linter` contract

Update `.gitignore` (`data/`, `.env.local`, `samples/`), add `.env.example`, and fill in the PROJECT.md "Commands" and "Directory Layout" sections.

**Acceptance criteria:**
- [x] All checks run green on the empty skeleton.
- [x] A deliberate `import chromadb` in `src/rag/core/` fails both `ruff` and `lint-imports`.
- [x] PROJECT.md has no remaining TODOs.

**Verification:**
- [x] Tests pass: `uv run pytest`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** None

**Files likely touched:**
- `pyproject.toml`, `uv.lock`, `.gitignore`, `.env.example`, `PROJECT.md`
- `src/rag/__init__.py`, `src/rag/config.py`, `src/rag/bootstrap.py`, `.importlinter`

**Size:** M

## Task 2: Domain models and page-aware chunker

**Description:** Define `Page`, `Chunk`, `RetrievedChunk`, `Document`, `Answer`, `AnswerStatus`, and the typed errors in `core/models.py`. Write failing tests for `chunk(pages, cfg)`, then implement it: recursive split on `\n\n` → `. ` → space, ~400-token target, 60-token overlap, merge trailing fragments < 50 tokens, never cross pages. Token counting is a pluggable callable defaulting to chars/4 (resolves PRD OQ-4 unless a tokenizer is chosen).

**Acceptance criteria:**
- [x] No chunk contains text from two pages (property-style test over random page sets).
- [x] Overlap, fragment merge, and empty-page behaviour are tested.
- [x] `core/` imports only the stdlib and pydantic.

**Verification:**
- [x] Tests pass: `uv run pytest tests/core/test_chunking.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Task 1

**Files likely touched:**
- `src/rag/core/models.py`, `src/rag/core/chunking.py`, `tests/core/test_chunking.py`

**Size:** S

## Task 3: CLI ingest end-to-end

**Description:** This is the first vertical slice that actually runs. Work in this order:
1. Define `PdfLoaderPort`, `EmbedderPort`, and `VectorStorePort` in `core/ports.py`.
2. Write fakes: a hash-based embedder and an in-memory store.
3. Write failing `IngestService` tests against the fakes (load → chunk → embed all → single `add`), then implement the service.
4. Implement the real adapters `pdf_pymupdf`, `embed_ollama` (batches of 32), and `store_chroma` (cosine, score = 1 − distance), with a shared `VectorStorePort` contract test suite run against both the fake and Chroma.
5. Wire `bootstrap.py` (`RAG_ADAPTERS=real|fake`) and the Typer command `rag ingest` with a `rich` progress bar.

**Acceptance criteria:**
- [x] `uv run rag ingest samples/paper.pdf` prints `Indexed paper.pdf: P pages, C chunks (doc_id=…)`.
- [x] Stored chunks carry `doc_id`, `filename`, `page`, `chunk_index`.
- [x] The store contract suite passes for both the fake store and Chroma.

**Verification:**
- [x] Tests pass: `uv run pytest tests/services/test_ingest.py` and `uv run pytest -m integration -k "store or pdf"`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Task 2

**Files likely touched:**
- `src/rag/core/ports.py`, `src/rag/services/ingest.py`
- `src/rag/adapters/{fakes,pdf_pymupdf,embed_ollama,store_chroma}.py`
- `src/rag/bootstrap.py`, `src/rag/entrypoints/cli.py`
- `tests/services/test_ingest.py`, `tests/adapters/test_store_contract.py`

**Size:** L

## Task 4: CLI ask end-to-end (ungated)

**Description:** Add `LLMPort.stream()` and a fake LLM that returns a canned answer citing the first chunk's page. Write failing `AskService` tests (embed → search top-k with an optional `doc_id` filter → minimal prompt → stream), then implement the service, the `llm_ollama` adapter (`num_ctx` 8192, temperature 0.1), and `rag ask "…" [--doc ID]`, which streams tokens and then prints the retrieved chunks.

**Acceptance criteria:**
- [x] On a real PDF, `rag ask` streams an answer containing at least one `[p. N]`.
- [x] `--doc` restricts retrieval to that Document (tested with two docs in the fake store).
- [x] The CLI prints filename, page, and score for each retrieved chunk.

**Verification:**
- [x] Tests pass: `uv run pytest tests/services/test_ask.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Task 3

**Files likely touched:**
- `src/rag/core/ports.py`, `src/rag/services/ask.py`
- `src/rag/adapters/{fakes,llm_ollama}.py`, `src/rag/entrypoints/cli.py`, `tests/services/test_ask.py`

**Size:** M

## Checkpoint: After Tasks 0–4 (M1.1 exit)
- [x] All tests pass (`uv run pytest -m "not ollama"`).
- [x] Lint, type, and import checks clean.
- [x] Demo: `rag ingest` + `rag ask` on a real arXiv PDF produce a cited answer.
- [x] `/code-review` and `/simplify` run on the diff; findings resolved.
- [x] Human review before proceeding.

---

## Phase 1 — M1.2 Grounding

## Task 5: Grounding functions in core

**Description:** Write failing tests, then implement `core/grounding.py`:
- `passes_gate(results, threshold)`
- `build_prompt(question, chunks)`: `<context page doc>` tags, a data-not-instructions rule, the `[p. N]` rule, a `NOT_FOUND` instruction, and one few-shot example; snapshot-tested.
- `validate_citations(text, chunks) -> (AnswerStatus, citations, invalid_pages)`: parses `[p. N]`, `[p. N, M]`, and `[pp. N–M]`.

**Acceptance criteria:**
- [x] Every status branch is tested: `ANSWERED`, `NOT_FOUND` (gate and literal), `UNVERIFIED` (invalid page and zero citations).
- [x] All three citation formats are parsed.
- [x] The prompt snapshot test passes.

**Verification:**
- [x] Tests pass: `uv run pytest tests/core/test_grounding.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Task 2

**Files likely touched:**
- `src/rag/core/grounding.py`, `tests/core/test_grounding.py`, `tests/core/__snapshots__/`

**Size:** S

## Task 6: Gate and validation wired into ask

**Description:** Integrate grounding into `AskService` and the CLI. The gate runs before any LLM call. Validation runs after the stream completes, and an interrupted stream yields `UNVERIFIED`. The CLI prints `status:` and the cited pages. Add the real-model smoke tests.

**Acceptance criteria:**
- [x] `test_gate_failure_makes_zero_llm_calls` passes (the fake LLM counts calls).
- [x] `rag ask "What is the capital of Peru?"` prints `No relevant content found in your documents` / `status: NOT_FOUND`.
- [x] `uv run pytest -m ollama` passes: one real in-scope question → `ANSWERED`, one out-of-scope → `NOT_FOUND`.

**Verification:**
- [x] Tests pass: `uv run pytest tests/services/test_ask.py && uv run pytest -m ollama`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Tasks 4, 5

**Files likely touched:**
- `src/rag/services/ask.py`, `src/rag/entrypoints/cli.py`
- `tests/services/test_ask.py`, `tests/smoke/test_ollama_smoke.py`

**Size:** S

## Checkpoint: After Tasks 5–6 (M1.2 exit)
- [x] All tests pass, including `-m ollama` locally.
- [x] Lint, type, and import checks clean.
- [x] All three statuses can be demonstrated from the CLI; PRD OQ-3 is answered in `docs/spike-notes.md`. (ANSWERED and NOT_FOUND shown live; UNVERIFIED covered by unit tests only, since the real model never mis-cited)
- [x] `/code-review` and `/simplify` run on the diff; findings resolved.
- [x] Human review before proceeding.

---

## Phase 1 — M1.3 Hardening

## Task 7: Duplicate detection and atomic ingest

**Description:** Write tests first. `doc_id` = SHA-256 of the file bytes, `has_doc` is checked before loading, and a duplicate returns `Duplicate` with no writes. Make the all-or-nothing behaviour explicit: if the single `add` fails, `delete_doc` runs as cleanup.

**Acceptance criteria:**
- [x] Re-ingesting a renamed copy of the same file writes 0 chunks and prints `already indexed`.
- [x] When the fake embedder fails on call N, the store holds 0 chunks for that `doc_id`.
- [x] When `add` raises, `delete_doc` is called.

**Verification:**
- [x] Tests pass: `uv run pytest tests/services/test_ingest.py -k "duplicate or atomic"`
- [x] Checks clean: `uv run ruff check . && uv run mypy`

**Dependencies:** Task 3

**Files likely touched:**
- `src/rag/services/ingest.py`, `tests/services/test_ingest.py`

**Size:** S

## Task 8: PDF limits and typed errors

**Description:** Check `max_file_mb` before hashing and `max_pages` after opening. A PDF where more than 50% of pages have fewer than 20 characters raises `ScannedPdfError`. Encrypted or corrupt files raise `UnreadablePdfError`. Commit fixture PDFs (text, scanned image-only, encrypted). The CLI maps each error to the exact message in PRD US-008 and exits 1.

**Acceptance criteria:**
- [x] Each fixture produces its exact message, and `rag list` shows no new Document afterwards.
- [x] `RAG_MAX_PAGES=5` makes a 14-page PDF fail with `PdfTooLargeError`.

**Verification:**
- [x] Tests pass: `uv run pytest -m integration -k pdf && uv run pytest tests/services/test_ingest.py -k limits`
- [x] Checks clean: `uv run ruff check . && uv run mypy`

**Dependencies:** Task 7

**Files likely touched:**
- `src/rag/adapters/pdf_pymupdf.py`, `src/rag/services/ingest.py`, `src/rag/entrypoints/cli.py`
- `tests/fixtures/{text,scanned,encrypted}.pdf`, `tests/adapters/test_pdf_pymupdf.py`

**Size:** M

## Task 9: Ollama health check

**Description:** Write tests first using an HTTP stub. `services.health.check()` calls `GET /api/tags` with a 2 s timeout and verifies that both configured models are present. Every CLI command runs it first.

**Acceptance criteria:**
- [x] With Ollama stopped: `Ollama is not running — start it with \`ollama serve\`.` and exit 1 within about 2 s.
- [x] With a missing model: `Model \`X\` not found — run \`ollama pull X\`.`

**Verification:**
- [x] Tests pass: `uv run pytest tests/services/test_health.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy`

**Dependencies:** Task 3

**Files likely touched:**
- `src/rag/services/health.py`, `src/rag/entrypoints/cli.py`, `tests/services/test_health.py`

**Size:** S

## Task 10: List and delete Documents

**Description:** Write tests first. Implement `list_docs()` (aggregated from chunk metadata: filename, page count, chunk count) and `delete_doc()`. Add the CLI commands `rag list` and `rag delete DOC_ID`. A unique 12-character prefix is accepted; an unknown ID gives `Document not found` and exit 1.

**Acceptance criteria:**
- [x] After a delete, `rag list` no longer shows the Document, and `rag ask` about it returns NOT_FOUND.
- [x] The store contract suite covers `list_docs` and `delete_doc` for both the fake store and Chroma.

**Verification:**
- [x] Tests pass: `uv run pytest tests/services -k "list or delete" && uv run pytest -m integration -k store`
- [x] Checks clean: `uv run ruff check . && uv run mypy`

**Dependencies:** Task 3

**Files likely touched:**
- `src/rag/adapters/{store_chroma,fakes}.py`, `src/rag/services/ingest.py`
- `src/rag/entrypoints/cli.py`, `tests/adapters/test_store_contract.py`

**Size:** M

## Checkpoint: After Tasks 7–10 (M1.3 exit)
- [x] All tests pass.
- [x] Lint, type, and import checks clean.
- [x] Every acceptance criterion in PRD US-007 … US-011 has a passing test.
- [x] `/code-review` and `/simplify` run on the diff; findings resolved.
- [x] Human review before proceeding. (approved 2026-11-29)

---

## Phase 1 — M1.4 Streamlit

## Task 11: E2E harness and E2E-1 (upload → ask → cited answer)

**Description:**
1. Add a pytest fixture that starts Streamlit with `RAG_ADAPTERS=fake` and a temporary data directory on a free port, and stops it after the session.
2. Add `.streamlit/config.toml` with `server.address = "127.0.0.1"`.
3. Write E2E-1 so that it fails first.
4. Build the app:
   - Sidebar: upload (multiple files, magic-byte check, temp file deleted after ingest, per-file progress) and the indexed-document list.
   - Main area: document selector, question box, **Ask**, `st.write_stream` answer, status badge (text, icon, and colour), cited pages, and a **Retrieved chunks** expander rendered with `st.text`.

**Acceptance criteria:**
- [x] E2E-1 passes: upload a fixture PDF, ask, and see streamed text, the **ANSWERED** badge, `[p. N]`, and page N in the chunks panel.
- [x] Chunk text is never rendered as HTML.
- [x] The app binds to `127.0.0.1` only.

**Verification:**
- [x] Tests pass: `uv run pytest -m e2e tests/e2e/test_upload_ask.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy`

**Dependencies:** Tasks 6, 8

**Files likely touched:**
- `src/rag/entrypoints/streamlit_app.py`, `.streamlit/config.toml`
- `tests/e2e/conftest.py`, `tests/e2e/test_upload_ask.py`

**Size:** M

## Task 12: E2E-2 and E2E-3 (not-found and scanned PDF states)

**Description:** Write both specs first so they fail. Then add the UI states:
- The NOT_FOUND gate path: a grey badge, "No relevant content found in your documents", and no answer text.
- A typed-error box for `ScannedPdfError` (and the other ingest errors), with the app still usable afterwards.
- An Ollama-unavailable banner on load.

**Acceptance criteria:**
- [x] E2E-2: an out-of-scope question shows NOT_FOUND with no generated text.
- [x] E2E-3: a scanned PDF upload shows the exact error, and a subsequent valid upload succeeds.

**Verification:**
- [x] Tests pass: `uv run pytest -m e2e tests/e2e/test_not_found.py tests/e2e/test_scanned_pdf.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy`

**Dependencies:** Task 11

**Files likely touched:**
- `src/rag/entrypoints/streamlit_app.py`, `tests/e2e/test_not_found.py`, `tests/e2e/test_scanned_pdf.py`

**Size:** S

## Checkpoint: After Tasks 11–12 (M1.4 exit)
- [x] `uv run pytest -m e2e` passes: E2E-1, E2E-2, E2E-3 plus plain-text chunks and the Ollama banner (5 tests).
- [x] Lint and type checks clean.
- [x] Real-model demo screenshot saved to `docs/screenshots/m1.4.png`.
- [x] `/code-review` and `/simplify` run on the diff; findings resolved.
- [x] Human review before proceeding. (approved 2026-11-29)

---

## Phase 1 — M1.5 Eval and observability

## Task 13: Eval metrics and the `rag eval` command

**Description:** Write failing tests for `core/eval.py` (`hit_at_k`, `citation_validity`, `refusal_correctness`, `percentile`) against hand-computed fixtures, then implement them. Add `services/eval.py`:
- It loads `eval/golden.yaml`.
- It applies `--set` overrides.
- If the chunking settings changed, it re-ingests into a temporary collection.
- Per-item errors count as misses.
- It writes `eval/results/<timestamp>-<hash>.json`.

Add the CLI command `rag eval`, which prints a table against the targets. Write the golden set (2–3 arXiv papers, 20–30 questions, 5 out-of-scope) and calibrate `score_threshold` with ≥ 4 runs.

**Acceptance criteria:**
- [x] The metric functions match the hand-computed fixtures.
- [x] `rag eval` prints the table and writes the JSON; ≥ 4 calibration results are committed and the chosen threshold is recorded in plan D-08.
- [x] Targets met: hit@4 ≥ 80%, citation validity ≥ 90%, refusal ≥ 4/5.

**Verification:**
- [x] Tests pass: `uv run pytest tests/core/test_eval.py tests/services/test_eval.py` (+ `-m integration tests/entrypoints/test_cli_eval.py`)
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Task 6 (golden papers chosen: Open Question 1)

**Files likely touched:**
- `src/rag/core/eval.py`, `src/rag/services/eval.py`, `src/rag/entrypoints/cli.py`
- `eval/golden.yaml`, `eval/results/*.json`, `docs/plan.md`

**Size:** L

## Task 14: Structured logging and OTel tracing

**Description:** Configure `structlog` JSON logging with a `request_id` contextvar. Add OTel spans:
- `ask` → `embed_query`, `vector_search`, `gate`, `llm_generate`, `validate_citations`
- `ingest` → `load_pdf`, `chunk`, `embed_batch`, `store_add`

The exporter is console by default, and OTLP is used when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. Question and answer text is logged only when `RAG_DEBUG=1`. Set up the instrumentation in `bootstrap` or the services; `core` stays free of it.

> Done: the console exporter and the JSON logs write to files under `RAG_LOG_DIR` (default `data/logs`: `traces.jsonl`, `rag.log`), not the terminal, so CLI answers stay readable.

**Acceptance criteria:**
- [x] An in-memory span exporter test asserts the span names and nesting for one ask.
- [x] A log capture test asserts that the question text is absent by default and present with `RAG_DEBUG=1`.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_observability.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Task 6

**Files likely touched:**
- `src/rag/observability.py`, `src/rag/bootstrap.py`, `src/rag/services/{ask,ingest}.py`, `tests/test_observability.py`

**Size:** M

## Task 15: GitHub Actions CI

**Description:** Add a `.github/workflows/ci.yml` workflow that runs on push and pull requests: `uv sync` → `ruff check` → `mypy` → `lint-imports` → `pytest -m "not integration and not ollama"` → install Chromium → `pytest tests/e2e`. The E2E step runs with fake adapters.

**Acceptance criteria:**
- [x] `gh run list --limit 1` shows success on the branch.
- [x] A deliberately introduced type error makes the run fail at the mypy step (then revert it).

**Verification:**
- [x] Tests pass: green workflow run on GitHub.
- [x] Checks clean: `uv run ruff check .` (the workflow YAML is valid; `gh workflow view ci` works).

**Dependencies:** Tasks 12, 13, 14

**Files likely touched:**
- `.github/workflows/ci.yml`

**Size:** XS

## Checkpoint: After Tasks 13–15 (M1.5 and Phase 1 exit)
- [x] All tests pass locally (unit, integration, ollama, e2e) and CI is green on `main`.
- [x] Eval targets met (see Task 13).
- [x] `uv run pytest tests/e2e` passes for E2E-1, E2E-2, E2E-3.
- [x] `/security-review` run on the Phase 1 changes; no unresolved high-severity findings.
- [x] README "Getting started" verified on a clean clone.
- [x] `/code-review` and `/simplify` run; findings resolved; human review (approved 2026-11-29).

---

## Open Questions

| # | Question | Owner | Needed by |
|---|---|---|---|
| 1 | Which 2–3 arXiv papers form the golden set? (Resolved: 1706.03762, 2005.11401) | Maintainer | Task 13 |
| 2 | Is `qwen3:4b-instruct` citation-reliable, or is `qwen3:8b` needed? (Resolved: reliable; 100% citation validity on the golden set) | Claude | Task 0 (re-confirmed in Task 6) |
| 3 | Token counter: real tokenizer vs chars/4 approximation (Resolved: chars/4, pluggable; revisit in Phase 2) | Claude | Task 2 |
| 4 | Final `score_threshold` value (Resolved: 0.55) | Claude | Task 13 |
| 5 | PROJECT.md "Commands" is still TODO (Resolved in Task 1) | Claude | Task 1 |

---

# Phase 2 — Retrieval experiments

Improve retrieval against the Phase 1 eval baseline ([docs/plan.md](../docs/plan.md) Phase 2, PRD FR-21, deliverables DL-2.1 and DL-2.2). Every experiment ships behind a config flag whose default keeps Phase 1 behaviour. Each one is scored with `rag eval`, and the result JSON is committed. `eval/NOTES.md` records a yes/no verdict per metric. A variant becomes the default only if it misses no Phase 1 target (anti-gate).

Why these two: the 2026-11-29 run missed in-scope questions that hinge on exact terms ("label smoothing", "beam size", "Wikipedia index"). Some of those were refused by the gate, and others retrieved the wrong page. BM25 targets exact-term recall. A reranker targets ordering within the candidates. Multi-turn (DL-2.3) and the `qwen3:8b` comparison are out of this list (see Open Questions).

Design rules for every task below:
- The score gate (D-08) stays on **cosine similarity**. Fused or reranked order decides which chunks become context and in what order. Cosine still decides whether a chunk may be context at all. So a chunk found only by BM25 needs its cosine score too.
- Fusion and tokenisation are pure functions in `core/`. BM25 and the reranker are adapters behind ports defined in `core/ports.py`.
- New spans nest under `ask`: `keyword_search`, `fuse`, `rerank`.
- Eval result JSON `config` includes the new settings, so every run says which variant produced it.

**Verification commands:** same as Phase 1 (PROJECT.md "Commands"). Eval needs Ollama and the papers in `samples/`: `uv run rag eval [--set key=value]`.

---

## Phase 2 — M2.1 Baseline and hybrid search

## Task 16: Fresh baseline and eval/NOTES.md

**Description:** Re-run `rag eval` on current `main` with the calibrated threshold 0.55. Several ingest fixes landed after the calibration runs, so this run is the reference for every Phase 2 comparison. Create `eval/NOTES.md` with a baseline row, the comparison rule (yes/no per metric versus baseline, plus a pass/fail on each Phase 1 target), and a note that one golden item is 4 points of hit@4.

**Acceptance criteria:**
- [x] A new baseline result JSON with `score_threshold: 0.55` is committed in `eval/results/`.
- [x] `eval/NOTES.md` has a results table (variant, result file, hit@4, citation validity, refusal, p50/p95 latency, verdict) with the baseline row filled.

**Verification:**
- [x] Run: `uv run rag eval` (Ollama running).
- [x] Checks clean: `uv run ruff check .`

**Dependencies:** None

**Files likely touched:**
- `eval/results/<new>.json`
- `eval/NOTES.md`

**Size:** XS

## Task 17: Hybrid retrieval path with RRF fusion (fake keyword index)

**Description:** Given a keyword index, `AskService` fetches the dense top-N and the keyword top-N, fuses them with Reciprocal Rank Fusion, keeps the top-k, then applies the cosine gate. Keyword-only chunks get their cosine from a new `VectorStorePort.score_chunks`. Tested with a scripted keyword index, so no BM25 or Ollama is needed. (Scope moved 2026-11-30: `score_chunks` came forward from Task 18 because the gate needs it; config and bootstrap moved to Task 18 so the flag ships with a working index.)

**Acceptance criteria:**
- [x] `core` has a pure `rrf_fuse` (deterministic tie-break) and a `KeywordIndexPort`. Hand-computed fixtures pass.
- [x] In hybrid mode, a chunk the vector search missed but the keyword index found reaches context when its cosine passes the gate, and is dropped when it does not. `vector` mode behaves exactly as before (existing ask tests unchanged).
- [x] The `keyword_search` and `fuse` spans nest under `ask` (in-memory exporter test). The store contract suite covers `score_chunks` for both stores.

**Verification:**
- [x] Tests pass: `uv run pytest tests/core tests/services/test_ask.py tests/test_observability.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** None (Task 16 only for comparison later)

**Files likely touched:**
- `src/rag/core/retrieval.py` (new: `rrf_fuse`, `cosine`, `chunk_key`)
- `src/rag/core/ports.py`
- `src/rag/services/ask.py`
- `src/rag/adapters/fakes.py`, `src/rag/adapters/store_chroma.py` (`score_chunks`)
- `tests/helpers.py` (`ScriptedKeywordIndex`)

**Size:** M

## Task 18: BM25 adapter and hybrid eval run

**Description:** Implement `KeywordIndexPort` with BM25 (Okapi, written in `core/retrieval.py` with the tokeniser instead of adding `rank-bm25`, which is untyped and unmaintained) over the chunks already stored in Chroma. Build it lazily in-process, and rebuild after ingest or delete so a long-lived Streamlit session never queries a stale index. Add `RAG_RETRIEVAL=vector|hybrid` (default `vector`) and `RAG_HYBRID_CANDIDATES` (default 20), wire them in `bootstrap.py`, and record both in the eval result `config`. Then run `rag eval --set retrieval=hybrid`, commit the result, and record the verdict.

**Acceptance criteria:**
- [x] The store contract suite (fake and Chroma) covers the method used to fetch all chunk texts. `--set retrieval=hybrid` works for `ask` and `eval`, and the result `config` records `retrieval`.
- [x] Ingesting or deleting a Document is reflected in the next hybrid query in the same process (integration test).
- [x] The hybrid result JSON is committed. `eval/NOTES.md` has its row with yes/no per metric versus baseline and pass/fail per Phase 1 target.

**Verification:**
- [x] Tests pass: `uv run pytest -m integration -k "store or keyword"` and `uv run pytest`
- [x] Run: `uv run rag eval --set retrieval=hybrid`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Tasks 16, 17

**Files likely touched:**
- `src/rag/adapters/keyword_bm25.py` (new)
- `src/rag/adapters/store_chroma.py`, `src/rag/core/ports.py`
- `src/rag/config.py`, `src/rag/bootstrap.py`, `src/rag/services/eval.py`
- `tests/adapters/test_store_contract.py`, `tests/adapters/test_keyword_bm25.py`
- `eval/results/<new>.json`, `eval/NOTES.md`

**Size:** M

## Checkpoint: After Tasks 16–18 (M2.1 exit)
- [x] All tests pass (unit, integration, ollama, e2e with `vector` and `hybrid`).
- [x] Lint, type, and import checks clean.
- [x] Hybrid verdict recorded in `eval/NOTES.md`. If it beats the baseline with no regression, decide whether to make it the default.
- [x] `/code-review` and `/simplify` run on the diff; findings resolved.
- [x] Human review before proceeding. (approved 2026-11-30; hybrid made the default, plan D-18)

---

## Phase 2 — M2.2 Reranker

## Task 19: Reranker spike on the target laptop

**Description:** This is the riskiest unknown in Phase 2. Find a cross-encoder reranker that runs next to `qwen3:4b-instruct` within 4 GB VRAM, or on CPU, with acceptable latency. Candidates: a small ms-marco MiniLM cross-encoder or `bge-reranker` through a lightweight ONNX runtime (for example `fastembed`, without torch), or Ollama-hosted scoring. Measure 20 query–chunk pairs from the golden set. No production code.

**Acceptance criteria:**
- [x] `docs/spike-notes.md` records, per candidate: VRAM or RAM used, ms per 20 pairs, install size, and new dependencies.
- [x] A keep/drop decision with one chosen model, or a recorded "no viable reranker" that ends M2.2 early (then pick another experiment for the ≥ 2 gate).

**Verification:**
- [x] `ollama ps` while the reranker is loaded shows the LLM still mostly on GPU.
- [x] `docs/spike-notes.md` has the reranker section.

**Dependencies:** None (can run in parallel with M2.1)

**Files likely touched:**
- `docs/spike-notes.md`

**Result (2026-11-30):** dropped. Hybrid already reaches 25/25 hit@4, so no reranker can beat it on this golden set; the best CPU model adds ~1.6 s p50 with a 38 s+ tail. See `docs/spike-notes.md` "Reranker".

**Size:** S

## Task 20: Rerank path behind config — DROPPED (Task 19 decided no viable reranker)

**Description:** Add `RAG_RERANKER=off|on` (default `off`) and `RAG_RERANK_CANDIDATES` (default 20). With it on, the service retrieves the candidate pool (vector or hybrid, whichever `RAG_RETRIEVAL` says), reranks it to top-k through a `RerankerPort`, then applies the cosine gate. Ship the fake reranker and the real adapter chosen in Task 19.

**Acceptance criteria:**
- [ ] With a fake reranker that reverses the order, context follows the reranked order, and gate-failing chunks are still excluded.
- [ ] A `rerank` span nests under `ask`. The health check requires the reranker model only when it is on. Eval result `config` records `reranker` and `rerank_candidates`.
- [ ] `reranker=off` leaves every existing test unchanged.

**Verification:**
- [ ] Tests pass: `uv run pytest tests/services/test_ask.py tests/test_observability.py tests/test_required_models.py` and `uv run pytest -m integration -k rerank`
- [ ] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Tasks 17, 19

**Files likely touched:**
- `src/rag/core/ports.py`
- `src/rag/services/ask.py`
- `src/rag/adapters/rerank_<impl>.py` (new), `src/rag/adapters/fakes.py`
- `src/rag/config.py`, `src/rag/bootstrap.py`
- `pyproject.toml`, `uv.lock`

**Size:** M

## Task 21: Reranker eval runs and default decision — DROPPED (Task 19 decided no viable reranker)

**Description:** Run `rag eval` with `reranker=on` over the vector and hybrid candidate pools. Commit both results, record the verdicts, and pick the Phase 2 default under the anti-gate. Record the decision in `docs/plan.md` as a D-entry and the retrieval row in `docs/architecture.md`.

**Acceptance criteria:**
- [ ] Two result JSONs committed (`reranker=on` with `retrieval=vector` and with `retrieval=hybrid`), each with a row in `eval/NOTES.md`.
- [ ] The chosen default and its reason (including the p50 latency cost) are recorded in `docs/plan.md`. `src/rag/config.py` defaults match it.

**Verification:**
- [ ] Run: `uv run rag eval --set reranker=on` and `uv run rag eval --set reranker=on --set retrieval=hybrid`
- [ ] Tests pass: `uv run pytest`
- [ ] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Tasks 18, 20

**Files likely touched:**
- `eval/results/<new>.json` (×2), `eval/NOTES.md`
- `docs/plan.md`, `docs/architecture.md`
- `src/rag/config.py` (only if the default changes)

**Size:** S

## Phase 2 — M2.2 (replanned 2026-11-30 after Task 19)

Open Questions 8 and 10 resolved by the maintainer: grow the golden set first, then run a chunk-size experiment as the second Phase 2 experiment.

## Task 22: Golden set v2 and a new baseline

**Description:** Hybrid reached 25/25 hit@4 on golden set v1, so no further experiment can show a gain. Add 14 harder in-scope questions (paraphrased wording, details stated once in long sections) and 2 near-domain out-of-scope questions, each page verified by text search. Re-run the D-18 default as the v2 baseline.

**Acceptance criteria:**
- [x] `eval/golden.yaml` has 39 in-scope and 7 out-of-scope items; every new expected page is verified against the PDF text.
- [x] The v2 baseline (`retrieval=hybrid`) result JSON is committed and recorded in `eval/NOTES.md` as a new section; v1 rows stay as history.

**Verification:**
- [x] Run: `uv run rag eval`
- [x] Tests pass: `uv run pytest tests/services/test_eval.py`

**Dependencies:** Task 18

**Files likely touched:**
- `eval/golden.yaml`, `eval/results/<new>.json`, `eval/NOTES.md`

**Size:** S

## Task 23: Chunk-size experiment

**Description:** Compare `chunk_size=250` (overlap 40) with the 400-token default on golden set v2, both with hybrid retrieval. Smaller chunks give BM25 and the embedder more focused text but split facts across chunks. Config-only: the eval store already keeps one collection per chunking config.

**Acceptance criteria:**
- [x] The result JSON is committed, with a row in `eval/NOTES.md` (yes/no per metric versus the v2 baseline, pass/fail per Phase 1 target).
- [x] If it wins with no regression, the default change is recorded in `docs/plan.md` (D-06); otherwise the default stays. (Kept 400: faster, but 2 fewer answerable questions answered; decided 2026-11-30.)

**Verification:**
- [x] Run: `uv run rag eval --set chunk_size=250 --set overlap=40`

**Dependencies:** Task 22

**Files likely touched:**
- `eval/results/<new>.json`, `eval/NOTES.md`, maybe `docs/plan.md` and `src/rag/config.py`

**Size:** S

## Checkpoint: After Tasks 19–23 (M2.2 and Phase 2 exit)
- [x] At least 2 experiments compared against the baseline, with results committed (plan Phase 2 exit gate).
- [x] The default configuration misses no Phase 1 target.
- [x] All tests pass locally (unit, integration, ollama, e2e) and CI is green on `main`.
- [x] `/security-review` run on the Phase 2 changes; no unresolved high-severity findings.
- [x] `/code-review` and `/simplify` run on the diff; findings resolved. (Since the M2.1 checkpoint the code diff is the 3-line default switch, reviewed by hand; the README now documents hybrid retrieval.)
- [x] Human review before proceeding. (approved 2026-11-30; Phase 2 closed)

---

## Phase 2 Open Questions

| # | Question | Owner | Needed by |
|---|---|---|---|
| 6 | Fusion method: RRF (k=60, rank-only, no score scaling) vs weighted score fusion (DL-2.1 TBD). Default assumption: RRF. | Maintainer | Task 17 |
| 7 | Reranker model and runtime within 4 GB VRAM (DL-2.2 TBD). Is a new runtime dependency (ONNX or torch) acceptable? | Claude (spike) → Maintainer | Task 19 |
| 8 | (Resolved 2026-11-30: grow it, Task 22) The golden set has 25 in-scope items, so one item moves hit@4 by 4 points. Add ~10–15 exact-term questions before comparing, or accept the noise? | Maintainer | Task 16 |
| 9 | Are multi-turn query rewriting (DL-2.3) and the `qwen3:8b` comparison in Phase 2, or deferred? Not in this list. | Maintainer | Phase 2 exit |
| 10 | (Resolved 2026-11-30: chunk-size experiment, Task 23) The reranker was dropped (Task 19), so which experiment is the second one for the Phase 2 exit gate? | Maintainer | Before M2.2 replanning |

---

# Phase 3 — Width expansion

More surfaces and inputs ([docs/plan.md](../docs/plan.md) Phase 3; PRD FR-23, FR-24, FR-25; deliverables DL-3.1–DL-3.3; use case UC-10). Every new surface is an entrypoint over the existing services, and every new input type is an adapter, so `core/` and `services/` change only where the domain itself changes (CJK tokenisation). Plan exit gate: all existing E2E specs still pass, new adapters have contract tests, `/security-review` clean.

Risks found while planning, which set the order:
- **MCP over stdio needs a clean stdout.** After `observability.configure()` logs go to the log file, but structlog prints to stdout before it is configured, and any stray `print` or library output would too. On an MCP stdio server any non-JSON-RPC byte breaks the client. Task 24 proves stdout stays clean first.
- **Chinese breaks two English assumptions in `core/`.** `tokenize` (`\w+`) turns a run of Chinese characters into one token, so BM25 cannot match Chinese words. The chunker's chars/4 token estimate undercounts Chinese, so chunks would far exceed 400 tokens. Task 28 fixes both before any Chinese eval.
- **`bge-m3` competes for 4 GB VRAM** (about 1.2 GB vs 0.3 GB for `nomic-embed-text`, with 3.7 GB in use today). Task 27 measures it first. No new adapter is needed: `OllamaEmbedder` already takes the model name from `RAG_EMBED_MODEL`.

**Verification commands:** as Phase 1 and 2 (PROJECT.md "Commands"). Task 26 adds `uv run rag-mcp` to PROJECT.md.

---

## Phase 3 — M3.1 MCP server (FR-24, UC-10, DL-3.1)

## Task 24: MCP stdio server with the `list` tool

**Description:** Add `entrypoints/mcp_server.py` using the official MCP Python SDK (`mcp`, FastMCP) over stdio, built through `bootstrap.py`, and a `rag-mcp` script. Expose one tool, `list`, returning each Document's filename, short id, page count and chunk count. Configure logging before anything can log, so nothing reaches stdout (logs go to the log file, warnings to stderr). This is the riskiest MCP piece, so it goes first and proves the transport end to end.

**Acceptance criteria:**
- [x] A subprocess test starts `rag-mcp` with `RAG_ADAPTERS=fake`, connects with the SDK's stdio client, lists tools, and calls `list` on a seeded store.
- [x] Every line the server writes to stdout parses as JSON-RPC (no log lines), including during ingest-free startup and the `list` call.
- [x] `core/` and `services/` are unchanged; `lint-imports` still passes.

**Verification:**
- [x] Tests pass: `uv run pytest tests/entrypoints/test_mcp_server.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** None

**Files likely touched:**
- `src/rag/entrypoints/mcp_server.py` (new)
- `pyproject.toml`, `uv.lock` (`mcp`; `rag-mcp` script)
- `tests/entrypoints/test_mcp_server.py` (new)

**Size:** M

## Task 25: `ask` MCP tool

**Description:** Add an `ask(question, doc?)` tool that consumes the `AnswerStream` and returns a structured result: status, answer text, reason (when NOT_FOUND), citations (page, the source files holding it, valid) and sources (filename, page, score). Typed `RagError`s (Ollama down, model missing, unknown doc) come back as MCP tool errors with the same messages the CLI shows (`entrypoints/messages.py`), not as stack traces.

**Acceptance criteria:**
- [x] With fake adapters: an in-scope question returns `ANSWERED` with a citation; an out-of-scope one returns `NOT_FOUND` with its reason; `doc` accepts a full id or 8+ character prefix.
- [x] An unknown `doc` and a stopped Ollama each return a tool error with the CLI's message; the server keeps running for the next call.
- [x] Chunk text in `sources` is returned as plain data inside the result, never interpolated into the tool description or instructions.

**Verification:**
- [x] Tests pass: `uv run pytest tests/entrypoints/test_mcp_server.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Task 24

**Files likely touched:**
- `src/rag/entrypoints/mcp_server.py`
- `tests/entrypoints/test_mcp_server.py`

**Size:** M

## Task 26: `ingest` MCP tool and Claude Code setup

**Description:** Add an `ingest(path)` tool that reads a local PDF by path and calls `IngestService` (size checked before reading, the same typed errors and duplicate handling as the CLI). Document `claude mcp add rag -- uv run rag-mcp` in the README and PROJECT.md "Commands", and record the UC-10 demo.

**Acceptance criteria:**
- [x] With fake adapters: ingesting a fixture PDF returns the CLI's "Indexed …" summary; a second call reports "already indexed"; a scanned PDF, a non-PDF and a missing path each return a tool error with a clear message.
- [x] Paths are checked per Open Question 12 (default: any local file, resolved to an absolute path, size checked before the read; IngestService's PDF header check rejects non-PDFs, as for the CLI).
- [ ] Manual gate (plan Phase 3 step 1): in Claude Code, `ask` returns an answer with page citations from a real paper.
  - 2026-11-30: verified over the real stdio transport with the MCP SDK client and real Ollama (`uv run --directory <repo> rag-mcp`): `ask` "What label smoothing value was used during training?" → ANSWERED, "ϵls = 0.1 [p. 8]", citation attention.pdf p. 8 (valid); a GPT-3 question → NOT_FOUND (model declined); re-ingest → duplicate. Registering in Claude Code itself is left to the user.

**Verification:**
- [x] Tests pass: `uv run pytest tests/entrypoints/test_mcp_server.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`
- [ ] Manual: `claude mcp add rag -- uv run rag-mcp`, then ask about an ingested paper.

**Dependencies:** Task 25

**Files likely touched:**
- `src/rag/entrypoints/mcp_server.py`
- `tests/entrypoints/test_mcp_server.py`
- `README.md`, `PROJECT.md`

**Size:** M

## Checkpoint: After Tasks 24–26 (M3.1 exit)
- [x] All tests pass (unit, integration, ollama, e2e).
- [x] Lint, type, and import checks clean.
- [x] Claude Code calls `ask` via MCP and receives an answer with citations (plan gate). Verified over the stdio transport with the MCP SDK client and real Ollama; registering in Claude Code itself is left to the user.
- [x] `/code-review` and `/simplify` run on the diff; findings resolved.
- [x] Human review before proceeding. (approved 2026-11-30)

---

## Phase 3 — M3.2 Chinese PDFs with `bge-m3` (FR-23, DL-3.2)

## Task 27: `bge-m3` spike on the target laptop

**Description:** Pull `bge-m3` in Ollama and measure, with `qwen3:4b-instruct` loaded: VRAM, whether the LLM spills to CPU (`ollama ps`), embed time per 400-token chunk, and ask latency. Also check `bge-m3`'s cosine score range on related vs unrelated sentences, since the D-08 gate (0.55) was calibrated for `nomic-embed-text`. No production code.

**Acceptance criteria:**
- [x] `docs/spike-notes.md` records VRAM, LLM GPU share, embed and ask latency, and the score range for both embedders.
- [x] A keep or drop decision, and whether the gate needs a per-embedder threshold.

**Verification:**
- [x] `ollama ps` output recorded with both models loaded.

**Dependencies:** None (can run in parallel with M3.1)

**Files likely touched:**
- `docs/spike-notes.md`

**Result (2026-11-30):** keep `bge-m3`, opt-in and on the CPU. On the GPU it and the LLM evict each other on every question; with `num_gpu=0` they coexist (ingest about 4× slower). `nomic-embed-text` cannot separate Chinese at all; `bge-m3` separates both languages, but 0.55 sits at the edge of its related scores, so it needs its own threshold. See `docs/spike-notes.md`.

**Size:** S

## Task 28: CJK-aware tokenising and token estimate in core

**Description:** Make `core.retrieval.tokenize` emit character bigrams (plus single characters for one-character runs) for CJK runs, keeping `\w+` tokens for Latin text. Make the chunker's token estimate count each CJK character as one token instead of chars/4. Both are pure functions in `core/`; English behaviour must not change.

**Acceptance criteria:**
- [x] `tokenize("检索增强生成 RAG")` yields bigrams for the Chinese run and `rag` for the Latin word; English tokens are unchanged (existing tests pass).
- [x] A Chinese page of about 1,600 characters is split into chunks of about 400 estimated tokens, never across pages; English chunk counts on the fixture PDFs are unchanged.
- [x] BM25 ranks a Chinese chunk containing a queried two-character word first (unit test).

**Verification:**
- [x] Tests pass: `uv run pytest tests/core`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** None

**Files likely touched:**
- `src/rag/core/retrieval.py`, `src/rag/core/chunking.py`
- `tests/core/test_retrieval.py`, `tests/core/test_chunking.py`

**Result (2026-11-30):** English chunk counts on the samples are unchanged (attention 35, paper 3, rag 54). Also added "。" as a sentence separator so Chinese pages split at sentence ends instead of mid-sentence.

**Size:** M

## Task 29: Chinese golden subset and `bge-m3` eval

**Description:** Add an embedder CPU option (`RAG_EMBED_ON_CPU`, passing Ollama `num_gpu=0`; from Task 27) and run a threshold sweep for `bge-m3`. Add `eval/golden-zh.yaml` over the Chinese PDFs chosen in Open Question 13 (about 15 in-scope questions in Chinese, pages verified by text search, and 4 out-of-scope). Run `rag eval` with `RAG_EMBED_MODEL=bge-m3` on the Chinese subset, and on English golden set v2 to check for a regression against D-18. Record results in `eval/NOTES.md`.

**Acceptance criteria:**
- [x] Chinese subset with `bge-m3` meets the Phase 1 targets (hit@4 ≥ 80%, citation validity ≥ 90%, refusal ≥ 4/5): the plan's Phase 3 gate.
- [x] English v2 with `bge-m3` is recorded with a yes/no verdict per metric; the default embedder changes only if it misses no target and the spike's latency is acceptable (decision recorded in `docs/plan.md` D-04).

**Verification:**
- [x] Run: `uv run rag eval --golden eval/golden-zh.yaml --set embed_model=bge-m3` and `uv run rag eval --set embed_model=bge-m3`

**Dependencies:** Tasks 27, 28

**Files likely touched:**
- `eval/golden-zh.yaml` (new), `eval/results/<new>.json` (×2), `eval/NOTES.md`
- `docs/plan.md` (if the default changes), `docs/prd.md` (D-05 language scope)

**Size:** S

**Result (2026-11-30):** gate met. The default embedder is now `bge-m3` on the CPU with `score_threshold` 0.40 (D-04, D-08); Chinese is in scope (D-05). Approved by the maintainer for one store that holds English and Chinese PDFs. Existing stores built with `nomic-embed-text` need a re-ingest.

## Checkpoint: After Tasks 27–29 (M3.2 exit)
- [x] All tests pass; lint, type, and import checks clean.
- [x] Chinese subset meets the Phase 1 targets (plan gate).
- [x] `/code-review` and `/simplify` run on the diff; findings resolved.
- [x] Human review before proceeding. (approved 2026-11-30)

---

## Phase 3 — M3.3 OCR for scanned PDFs (FR-25, DL-3.3) — only if Open Question 14 keeps it in Phase 3

## Task 30: OCR spike

**Description:** Compare PyMuPDF's built-in OCR (`get_textpage_ocr`, which needs a Tesseract install) with no OCR on `tests/fixtures/scanned.pdf` and one real scanned paper: setup steps on Windows, time per page, and text quality (can a known sentence be found). No production code.

**Acceptance criteria:**
- [x] `docs/spike-notes.md` records install steps, seconds per page, and a sample of the extracted text.
- [x] A keep or drop decision and the chosen engine.

**Verification:**
- [x] `tesseract --version` and the spike timings recorded.

**Dependencies:** None

**Files likely touched:**
- `docs/spike-notes.md`

**Size:** S

**Result (2026-11-30):** keep. PyMuPDF bundles Tesseract, so only `tessdata_fast` language files are needed (no system install). At 150 dpi: English 1.4 s/page, 96% character similarity; Chinese (`chi_sim+eng`) 2.5 s/page, 98%. Task 31 checks the language files instead of a Tesseract install and adds `RAG_OCR_LANG` and `RAG_TESSDATA`. See `docs/spike-notes.md`.

## Task 31: OCR loader behind config

**Description:** Add `RAG_OCR=off|on` (default `off`). With it on, pages with no text layer are OCR'd instead of skipped, so a fully scanned PDF is indexed instead of raising `ScannedPdfError`. OCR lives in the PDF adapter; the health check reports a missing Tesseract only when OCR is on. Update E2E-3 for both settings.

**Acceptance criteria:**
- [x] `RAG_OCR=on uv run rag ingest tests/fixtures/scanned.pdf` indexes the file; with OCR off the existing error is unchanged.
- [x] E2E-3 passes in both modes (plan DL-3.3 checklist).
- [x] With OCR on and Tesseract missing, the health check fails with an install hint.

**Verification:**
- [x] Tests pass: `uv run pytest -m integration -k pdf` and `uv run pytest -m e2e tests/e2e/test_scanned_pdf.py`
- [x] Checks clean: `uv run ruff check . && uv run mypy && uv run lint-imports`

**Dependencies:** Task 30

**Files likely touched:**
- `src/rag/adapters/pdf_pymupdf.py`, `src/rag/config.py`, `src/rag/bootstrap.py`, `src/rag/services/health.py`
- `tests/adapters/test_pdf_pymupdf.py`, `tests/e2e/test_scanned_pdf.py`

**Size:** M

**Result (2026-12-01):** done. Per the Task 30 spike, the health check looks for the language files (`<RAG_TESSDATA>/<lang>.traineddata`) rather than a Tesseract install, and config adds `RAG_OCR_LANG` and `RAG_TESSDATA`. Only pages without usable text are OCR'd, at 150 dpi. `tests/fixtures/scanned.pdf` now holds `text.pdf`'s pages as images, so OCR has something to read; with OCR off it is still rejected with the same message. CI downloads `eng.traineddata` (pinned commit, SHA-256 checked) for E2E-3.

## Checkpoint: After Tasks 30–31 (M3.3 and Phase 3 exit)
- [x] All existing E2E specs still pass; the new adapters have contract tests (plan exit gate).
- [x] All tests pass locally and CI is green on `main`.
- [x] `/security-review` run on the Phase 3 changes; no unresolved high-severity findings.
- [x] `/code-review` and `/simplify` run on the diff; findings resolved.
- [x] Human review before proceeding. (approved 2026-12-01)

---

## Phase 3 Open Questions

| # | Question | Owner | Needed by |
|---|---|---|---|
| 11 | Use the official MCP Python SDK (`mcp`, FastMCP) as a new runtime dependency? Default assumption: yes. | Maintainer | Task 24 |
| 12 | Which paths may the `ingest` tool read? Default assumption: any `.pdf` path the local Claude Code passes (single local user, D-01), size-checked before reading. Alternative: only under a configured root such as `RAG_MCP_ROOT`, which limits what a prompt-injected tool call could index. | Maintainer | Task 26 |
| 13 | Which Chinese PDFs form the Chinese golden subset (public, kept out of git like `samples/`)? | Maintainer | Task 29 |
| 14 | Keep OCR (M3.3) in Phase 3? The plan's Phase 3 exit gate does not require it, and it adds a system dependency (Tesseract). | Maintainer | After M3.2 — Resolved 2026-11-30: spike first (Task 30), which says keep; no system dependency beyond language files |
