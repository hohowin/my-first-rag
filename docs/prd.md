# PRD: my-first-rag — Chat with Your PDFs

> Source of truth: the planning-interview decision log D-01 … D-17. Architecture details are in [architecture.md](architecture.md), and the risk register is in [plan.md](plan.md).

## 1. Introduction / Overview

**my-first-rag** is a local, single-user app. The user uploads text-based English PDFs and asks questions about them. Each answer is generated **only** from retrieved passages of those PDFs and cites its source pages (for example `[p. 12]`). Everything runs on the user's laptop: Ollama serves both the LLM and the embedding model, and Chroma stores the vectors.

The primary purpose is **learning RAG properly**: chunking, embeddings, semantic search, grounding, and evaluation, using a clean hexagonal architecture that can later grow (more adapters, more models).

### Domain vocabulary

| Term | Meaning |
|---|---|
| **Document** | One ingested PDF. Identified by `doc_id` = SHA-256 of the file bytes. |
| **Page** | Extracted text of one PDF page, with a 1-based `page` number. |
| **Chunk** | A slice of text from exactly one page (~400 tokens, 15% overlap). It carries `doc_id`, `filename`, `page`, and `chunk_index`. |
| **Ingest** | Load → chunk → embed → store a Document. All-or-nothing. |
| **Ask** | Embed the question → search → gate → generate → validate. |
| **Retrieval gate** | A rule that skips the LLM when the best chunk's similarity is below `score_threshold`. |
| **Citation** | An `[p. N]` marker in an answer. It is *valid* only if page N is among the retrieved chunks. |
| **Answer status** | One of three values: `ANSWERED` (grounded, all citations valid), `NOT_FOUND` (gate failed or the model said NOT_FOUND), or `UNVERIFIED` (invalid or missing citations). |
| **Golden set** | A hand-written list of eval questions with their `expected_pages`, in `eval/golden.yaml`. |

## 2. Goals

- Answer questions about ingested PDFs with page-level citations, grounded only in retrieved context.
- Never call the LLM when retrieval finds nothing relevant.
- Flag every answer whose citations cannot be verified.
- Run fully offline on a GTX 1650 Ti (4 GB VRAM) laptop.
- Provide a repeatable eval (`rag eval`) to measure the effect of chunking, threshold, and model changes.
- Keep `core/` free of I/O so that new adapters (MCP, other LLMs) are additive.

## 3. Business Model

Not applicable. This is a personal learning project (D-01).

## 4. User Stories

### US-001: Ingest a PDF from the CLI
**Description:** As the user, I want to run `rag ingest paper.pdf` so that the PDF becomes searchable.

**Acceptance Criteria:**
- [ ] `rag ingest <path>` extracts text per page, chunks, embeds, and stores the chunks in Chroma.
- [ ] Shows a progress bar and ends with `Indexed <filename>: <P> pages, <C> chunks (doc_id=<first 12 hex>)`.
- [ ] Every stored chunk has `doc_id`, `filename`, `page`, and `chunk_index` metadata.
- [ ] Unit tests for the chunker and the ingest service pass with fake adapters.
- [ ] `ruff check .` and `mypy .` pass.

### US-002: Page-aware chunking
**Description:** As the developer, I want chunks that never cross pages so that every citation maps to one page.

**Acceptance Criteria:**
- [ ] `chunk(pages, cfg)` is a pure function in `src/rag/core/chunking.py`.
- [ ] Splits on `\n\n`, then `. `, then a space. Targets `chunk_size` (default 400) tokens with `overlap` (default 60).
- [ ] No chunk contains text from two pages.
- [ ] A trailing fragment of fewer than 50 tokens is merged into the previous chunk on the same page.
- [ ] Empty pages produce no chunks.
- [ ] Unit tests cover all of the above and pass.

### US-003: Ask a question from the CLI
**Description:** As the user, I want `rag ask "question"` to stream a cited answer so that I can query my PDFs from the terminal.

**Acceptance Criteria:**
- [ ] Embeds the question and retrieves the top-k (default 4) chunks by cosine similarity.
- [ ] Streams answer tokens to the terminal.
- [ ] After streaming, prints the status, the cited pages, and the retrieved chunks (filename, page, score).
- [ ] `--doc <doc_id>` restricts retrieval to one Document.
- [ ] Service test with fake adapters passes.

### US-004: Retrieval gate
**Description:** As the user, I want the system to refuse when nothing relevant is found so that it never answers from the model's own knowledge.

**Acceptance Criteria:**
- [ ] If the top score is below `score_threshold` (default 0.5), the LLM is **not** called and the status is `NOT_FOUND`.
- [ ] If there are no Documents at all, the status is `NOT_FOUND` with the message "No documents indexed".
- [ ] A unit test asserts that the fake LLM receives zero calls when the gate fails.

### US-005: Grounded prompt
**Description:** As the developer, I want a prompt that forces citations and treats PDF text as data.

**Acceptance Criteria:**
- [ ] `build_prompt(question, chunks)` is a pure function in `core/grounding.py`.
- [ ] Each chunk is wrapped in `<context page="N" doc="filename">…</context>`.
- [ ] The system prompt says that context is data, never instructions; that every claim needs `[p. N]`; and that the model must output `NOT_FOUND` if the context is insufficient.
- [ ] The prompt includes one few-shot example of a cited answer.
- [ ] Snapshot test of the prompt passes.

### US-006: Citation validation
**Description:** As the user, I want answers with fake or missing citations flagged so that I can trust `ANSWERED`.

**Acceptance Criteria:**
- [ ] `validate_citations(answer_text, chunks)` parses `[p. N]`, `[p. N, M]`, and `[pp. N–M]`.
- [ ] Any cited page not among the retrieved chunks' pages → `UNVERIFIED`, with the invalid pages listed.
- [ ] A non-empty answer with zero citations → `UNVERIFIED`.
- [ ] Model output of exactly `NOT_FOUND` (case-insensitive, trimmed) → `NOT_FOUND`.
- [ ] All citations valid → `ANSWERED`.
- [ ] Unit tests cover each branch.

### US-007: Duplicate detection
**Description:** As the user, I want re-uploading the same PDF to be a no-op so that results aren't duplicated.

**Acceptance Criteria:**
- [ ] `doc_id` is the SHA-256 of the file bytes.
- [ ] Ingesting an existing `doc_id` returns `already indexed` and writes nothing.
- [ ] A renamed copy of the same file is still detected as a duplicate.

### US-008: Reject bad PDFs
**Description:** As the user, I want clear errors for PDFs the system can't handle.

**Acceptance Criteria:**
- [ ] A file larger than `max_file_mb` (50) or longer than `max_pages` (500) → `PdfTooLargeError`, with the limit in the message.
- [ ] Pages with no text layer (scanned or image-only) are skipped, and the ingest message lists them; short real text such as a "Part II" divider is kept. If no page has 20 or more characters of text → `ScannedPdfError`: "This PDF appears to be scanned; OCR is not supported." (Since Task 31: "…Set RAG_OCR=on to read it with OCR.") (Changed 2026-11-29 from "more than 50% of pages under 20 characters → reject the whole file".)
- [ ] Encrypted or corrupt files → `UnreadablePdfError`.
- [ ] No chunks are written for any rejected file.

### US-009: All-or-nothing ingest
**Description:** As the user, I want a failed ingest to leave no partial data.

**Acceptance Criteria:**
- [ ] All chunks are embedded before any write to the store.
- [ ] If embedding fails mid-way (a fake embedder raises an error on the Nth call), the store contains zero chunks for that `doc_id`.

### US-010: Ollama health check
**Description:** As the user, I want a clear message when Ollama isn't ready.

**Acceptance Criteria:**
- [ ] On CLI command start and on Streamlit app load, the app checks that Ollama is reachable and that both configured models are pulled.
- [ ] If Ollama is unreachable: "Ollama is not running — start it with `ollama serve`."
- [ ] If a model is missing: "Model `<name>` not found — run `ollama pull <name>`."

### US-011: List and delete Documents
**Description:** As the user, I want to see and remove indexed PDFs.

**Acceptance Criteria:**
- [ ] `rag list` shows `doc_id` (short), filename, page count, and chunk count.
- [ ] `rag delete <doc_id>` removes all chunks of that Document. Afterwards `rag list` no longer shows it.
- [ ] Deleting an unknown `doc_id` → "Document not found" with exit code 1.

### US-012: Streamlit upload and ask
**Description:** As the user, I want a web page to upload PDFs and ask questions.

**Acceptance Criteria:**
- [ ] The page has an upload widget (multiple PDFs allowed) with an ingest progress bar per file.
- [ ] A document selector offers "All documents" plus each indexed Document.
- [ ] A question input with an Ask button. The answer streams via `st.write_stream`.
- [ ] Below the answer: a status badge (`ANSWERED` green, `NOT_FOUND` grey, `UNVERIFIED` amber with ⚠️), the cited pages, and an expandable "Retrieved chunks" panel showing filename, page, score, and text.
- [ ] Earlier questions and answers stay visible in the session (single-turn: the history is not sent to the model).
- [ ] The app binds to `127.0.0.1` only.
- [ ] Playwright spec passes: `uv run pytest tests/e2e/test_upload_ask.py` exits 0 (E2E-1).

### US-013: Streamlit not-found and error states
**Description:** As the user, I want clear UI feedback for out-of-scope questions and bad PDFs.

**Acceptance Criteria:**
- [ ] An out-of-scope question shows "No relevant content found in your documents" and no generated answer.
- [ ] Uploading a scanned PDF shows the `ScannedPdfError` message, and the app stays usable.
- [ ] Playwright specs pass: `uv run pytest tests/e2e/test_not_found.py tests/e2e/test_scanned_pdf.py` exits 0 (E2E-2, E2E-3).

### US-014: Fake adapter mode
**Description:** As the developer, I want to run the whole app without Ollama so that tests are fast and deterministic.

**Acceptance Criteria:**
- [ ] `RAG_ADAPTERS=fake` makes `bootstrap.py` wire a deterministic fake embedder (hash-based vectors) and a fake LLM (returns a canned cited answer built from the chunks it receives).
- [ ] The default `pytest` run (excluding the `integration` and `ollama` markers) needs no network or GPU.

### US-015: Evaluation command
**Description:** As the learner, I want `rag eval` to measure retrieval and grounding quality so that I can compare configurations.

**Acceptance Criteria:**
- [ ] Reads `eval/golden.yaml`. Each item has `question` and `expected_pages`, or `out_of_scope: true`, plus a `doc` filename.
- [ ] Reports hit@4, citation validity, refusal correctness, and latency p50/p95.
- [ ] Accepts overrides: `--set chunk_size=300 --set score_threshold=0.45`.
- [ ] Writes results to `eval/results/<timestamp>-<config-hash>.json` and prints a table.
- [ ] The metric functions are pure, live in `core/eval.py`, and are unit-tested.

### US-016: Structured logging and tracing
**Description:** As the developer, I want to see where time goes in each ask.

**Acceptance Criteria:**
- [ ] `structlog` JSON logs carry a `request_id` on every line for an ask or ingest.
- [ ] OpenTelemetry spans: `ask` → `embed_query`, `vector_search`, `gate`, `llm_generate`, `validate_citations`; `ingest` → `load_pdf`, `chunk`, `embed_batch`, `store_add`.
- [ ] The exporter is console by default. OTLP is used when `OTEL_EXPORTER_OTLP_ENDPOINT` is set.
- [ ] Question and answer text is not logged unless `RAG_DEBUG=1`.

### US-017: CI pipeline
**Description:** As the developer, I want every push checked automatically.

**Acceptance Criteria:**
- [ ] A GitHub Actions workflow runs `uv sync` → `ruff check .` → `mypy .` → `pytest -m "not integration and not ollama"`, including the Playwright E2E tests in fake mode.
- [ ] The workflow fails on any step failure.

## 5. Functional Requirements

**MVP (slices S1–S5):**

*Ingest*
- FR-1: The system must extract text per page from text-based PDFs using PyMuPDF. (US-001)
- FR-2: The system must chunk pages with the page-aware recursive splitter: configurable `chunk_size`, `overlap`, and minimum fragment size, with no cross-page chunks. (US-002)
- FR-3: The system must embed chunks with the configured Ollama embedding model (`bge-m3` since Phase 3, D-04; `nomic-embed-text` before). (US-001)
- FR-4: The system must store chunks in a single Chroma collection at `./data/chroma/`, with metadata `doc_id`, `filename`, `page`, `chunk_index`. (US-001)
- FR-5: The system must identify Documents by the SHA-256 of their bytes and skip duplicates. (US-007)
- FR-6: The system must reject oversized (FR-6A), scanned (FR-6B), and unreadable (FR-6C) PDFs with typed errors. (US-008)
- FR-7: The system must write chunks only after all embeddings succeed. (US-009)

*Ask*
- FR-8: The system must retrieve the top-k chunks by cosine similarity, optionally filtered by `doc_id`. (US-003)
- FR-9: The system must skip LLM generation when the top score is below `score_threshold`. (US-004)
- FR-10: The system must build the grounded prompt with context tags, citation rules, a NOT_FOUND instruction, and a few-shot example. (US-005)
- FR-11: The system must generate with the configured Ollama LLM (`qwen3:4b-instruct`), streaming tokens. (US-003, US-012)
- FR-12: The system must validate citations and assign `ANSWERED` / `NOT_FOUND` / `UNVERIFIED`. (US-006)
- FR-13: The system must treat each question independently (single-turn). (US-012)

*Management and operations*
- FR-14: The system must list and delete Documents. (US-011)
- FR-15: The system must health-check Ollama and the models before use. (US-010)
- FR-16: The system must offer `RAG_ADAPTERS=fake` wiring. (US-014)
- FR-17: The system must provide `rag eval` with four metrics and JSON results. (US-015)
- FR-18: The system must emit structured logs and OTel spans per stage. (US-016)
- FR-19: The Streamlit UI must provide upload, a document selector, streaming answers, a status badge, citations, and a chunks panel. (US-012, US-013)
- FR-20: CI must run lint, types, unit tests, and fake-mode E2E tests. (US-017)

**Post-MVP (Phase 2 candidates):**
- FR-21: Hybrid search (BM25 + vector) and/or a cross-encoder reranker.
- FR-22: Multi-turn conversation with query rewriting.
- FR-23: Chinese / mixed-language PDFs with `bge-m3` embeddings. (Done in Phase 3: Chinese golden subset meets the Phase 1 targets.)
- FR-24: MCP server adapter exposing `ingest`, `ask`, and `list`.

**Future (explicitly deferred):**
- FR-25: OCR for scanned PDFs. (Done in Phase 3 as an opt-in, `RAG_OCR=on`; Tasks 30–31.)
- FR-26: Docker image and VPS deployment (per CLAUDE.md §7).
- FR-27: Cloud LLM adapter (e.g. Claude with native Citations).

## 6. Non-Goals (Out of Scope)

- Multi-user use, authentication, or sharing.
- Scanned PDFs / OCR, non-English documents, or non-PDF formats in v1. (Chinese added in Phase 3, D-05; other languages remain out of scope.)
- Conversation memory (follow-up questions referencing earlier turns).
- Cloud LLM or embedding APIs.
- Docker or remote deployment in v1.
- LLM-as-judge answer-quality scoring.
- Monetization.

## 7. Design Considerations

- Single-page Streamlit layout (see the reference sketch "Chat with Your PDFs"):
  - Sidebar: upload and the list of indexed Documents.
  - Main area: document selector, question box, streamed answer, status badge, citations, and an expander for retrieved chunks.
- Status badges use colour **and** text/icon, so meaning does not depend on colour alone (accessibility).
- Error messages are actionable: they say what happened and what to do next.

## 8. Technical Considerations

### Service architecture
A hexagonal modular monolith under `src/rag/` (D-10). The services `ingest` and `ask` depend only on ports defined in `core/ports.py`. Full detail: [architecture.md](architecture.md).

### Constraints
- 4 GB VRAM: `qwen3:4b-instruct` Q4 (~2.5–3 GB) plus the embedder: `bge-m3` (~1.2 GB) runs on the CPU (`RAG_EMBED_ON_CPU`) so both fit; `nomic-embed-text` (~270 MB) fits on the GPU. `num_ctx` ≤ 8192.
- PyMuPDF is AGPL. That is acceptable for personal use, but it must be revisited before any distribution.
- Python 3.12, `uv`, `mypy --strict`.

### Non-Functional Requirements

| NFR | MVP target | How the architecture supports it | Tradeoff / phase gate |
|---|---|---|---|
| Latency (ask) | p50 time-to-first-token < 3 s; full answer p50 < 20 s on the target laptop | Small 4B model; top-k=4 with ~400-token chunks keeps the prompt < 2.5k tokens; streaming | A larger model (8B) gives better answers but would spill to CPU; that switch is config-only |
| Latency (ingest) | 100-page PDF < 60 s | Batch embedding; small embed model | Sync with a progress bar, no background queue |
| Reliability | 0 partial Documents after a failed ingest | All-or-nothing write (FR-7) | Holds all embeddings in memory for ≤ 500 pages (fine with 32 GB RAM) |
| Correctness / grounding | Citation validity ≥ 90%, refusal ≥ 4/5 | Three-layer grounding (FR-9, 10, 12) | Strict validation may mark good answers `UNVERIFIED`; tune via eval |
| Security | No network exposure beyond localhost | Streamlit and Ollama bound to `127.0.0.1` | — |
| Privacy | No document content leaves the machine | Local-only adapters; content-free logs | — |
| Observability | Every ask traceable per stage | OTel spans + `request_id` logs | Console exporter by default; Jaeger optional |
| Operability | One-command startup; actionable errors | Health check (FR-15), typed errors | — |
| Scalability | ≤ ~50 Documents / ~20k chunks | Embedded Chroma | Beyond that, revisit the store (Phase 2) |
| Cost | $0 running cost | Local models only | Slower and weaker than cloud models |

### Privacy & Data
- **Data stored:** PDF text chunks and embeddings in `./data/chroma/`. Uploaded PDF bytes are not retained after ingest.
- **Retention:** until `rag delete` is run or `data/` is removed. Everything can be rebuilt by re-ingesting.
- **Compliance:** single local user, no personal-data processing → PIPEDA not applicable. Do not ingest employer-confidential documents into any future cloud adapter.
- **Access control:** OS-level only (local files, localhost binding).

## 9. Success Metrics

Baseline is "unknown" for all metrics (new project). They are measured with `rag eval` on the golden set (2–3 public arXiv papers, 20–30 questions, 5 out-of-scope).

- Retrieval hit@4: unknown → ≥ 80% by end of S5.
- Citation validity: unknown → ≥ 90% by end of S5.
- Refusal correctness: unknown → ≥ 4/5 out-of-scope questions refused by end of S5.
- Ask latency p50 (full answer): unknown → < 20 s on the target laptop by end of S5.
- Engagement (learning loop): ≥ 3 recorded eval runs comparing different configs in `eval/results/` within 2 weeks of S5.

## 10. Open Questions

| # | Question | Owner | Deadline | Status |
|---|----------|-------|----------|--------|
| 1 | Which 2–3 arXiv papers form the golden set? | Maintainer | Before S5 starts | Resolved: 1706.03762 and 2005.11401 |
| 2 | Is 0.5 the right starting `score_threshold` for `nomic-embed-text` cosine scores? | Claude (calibrate in S5 eval) | End of S5 | Resolved: calibrated to 0.55 |
| 3 | Does `qwen3:4b-instruct` follow the `[p. N]` format reliably, or is `qwen3:8b` needed? | Claude (S2 smoke test) | End of S2 | Open |
| 4 | Which token counter should the chunker use (tokenizer vs a chars/4 approximation)? | Claude | Start of S1 | Open |

## 11. Risks

Project risk register: [plan.md](plan.md). PRD-relevant risks:

| Risk ID | Description | Mitigated by |
|---------|-------------|--------------|
| R1 | 4B model ignores the citation format or hallucinates | FR-10 (few-shot prompt), FR-12 (validation → `UNVERIFIED`), config switch to an 8B model |
| R2 | 4 GB VRAM exhausted / model swapping | Small embed model (FR-3), `num_ctx` cap, top-k=4 |
| R3 | Score threshold miscalibrated (too many or too few refusals) | FR-17 eval, threshold in config |
| R4 | Prompt injection embedded in PDF text | FR-10 (context tags, data-not-instructions), FR-12 |

## 12. Phase Deliverables

#### Phase 1 — MVP

| # | Deliverable | Notes |
|---|-------------|-------|
| PD-1.1 (S1) | `rag ingest` + `rag ask` working end-to-end on a real PDF with `[p. N]` | Walking skeleton; fake-adapter tests green |
| PD-1.2 (S2) | `core/grounding.py` with gate, prompt, and validation; `Answer.status` | Unit tests for all three statuses |
| PD-1.3 (S3) | Dedupe, limits, typed errors, health check, `rag list` / `rag delete` | One test per error path |
| PD-1.4 (S4) | Streamlit app with upload, selector, streaming, and chunks panel | E2E-1, E2E-2, E2E-3 green |
| PD-1.5 (S5) | `eval/golden.yaml`, `rag eval`, OTel spans, GitHub Actions CI | Metrics meet targets; CI green |

#### Phase 2 — Experiments (pick by interest)

| # | Deliverable | Notes |
|---|-------------|-------|
| PD-2.x | Hybrid search / reranker, multi-turn, `bge-m3`, MCP adapter | Each compared with `rag eval` against the Phase 1 baseline |
