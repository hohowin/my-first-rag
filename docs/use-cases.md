# Use Cases — my-first-rag

| Owner | Created | Status |
|---|---|---|
| Maintainer | 2026-11-28 | Draft v1 |

Companion docs: [prd.md](prd.md) · [architecture.md](architecture.md) · [plan.md](plan.md)

This document is the single reference for end-to-end interaction flows.

---

## Actors

| Actor | Role |
|---|---|
| **User** | The single local human. Uploads PDFs, asks questions, runs eval. Also acts as developer |
| **Browser** | Renders the Streamlit UI at `127.0.0.1:8501` |
| **entrypoints.streamlit_app** | Streamlit UI adapter |
| **entrypoints.cli** | Typer CLI adapter (`rag ingest / ask / list / delete / eval`) |
| **bootstrap** | Composition root; wires real or fake adapters (`RAG_ADAPTERS`) |
| **services.ingest** (`IngestService`) | Orchestrates ingest: validate → hash → dedupe → load → chunk → embed all → add |
| **services.ask** (`AskService`) | Orchestrates ask: embed → search → gate → prompt → stream → validate |
| **services.eval** (`EvalService`) | Runs the golden set through `AskService` and computes metrics |
| **services.health** | Checks Ollama reachability and model presence |
| **core.chunking / core.grounding / core.eval** | Pure domain logic |
| **adapters.pdf_pymupdf** | PDF text extraction |
| **adapters.embed_ollama / adapters.llm_ollama** | Ollama HTTP clients |
| **adapters.store_chroma** | Chroma `PersistentClient` at `./data/chroma` |
| **Ollama** | Local model server, `127.0.0.1:11434` (`qwen3:4b-instruct`, `nomic-embed-text`) |
| **Jaeger** (optional) | Local trace viewer |
| **GitHub Actions** | CI runner |

---

## UC-01: First-time setup and health check

**Goal:** the User gets from a fresh clone to a verified, working environment.

**Trigger:** the User clones the repo and runs the first command.

```mermaid
sequenceDiagram
  actor U as User
  participant OL as Ollama
  participant CLI as entrypoints.cli
  participant BS as bootstrap
  participant HL as services.health

  Note over U,OL: One-time setup
  U->>U: uv sync
  U->>OL: ollama pull qwen3:4b-instruct
  U->>OL: ollama pull nomic-embed-text
  U->>OL: ollama serve
  Note over U,HL: First command
  U->>CLI: rag list
  CLI->>BS: build container from Settings
  BS->>HL: check()
  HL->>OL: GET /api/tags, timeout 2s
  alt Ollama reachable and both models present
    OL-->>HL: model list
    HL-->>CLI: HealthReport ok
    CLI-->>U: No documents indexed yet
  else Ollama not reachable
    HL-->>CLI: OllamaUnavailableError
    CLI-->>U: Ollama is not running - start it with ollama serve, exit 1
  else Model missing
    OL-->>HL: model list without nomic-embed-text
    HL-->>CLI: ModelMissingError
    CLI-->>U: Model nomic-embed-text not found - run ollama pull, exit 1
  end
```

**Notes:**
- Traces to US-010 and FR-15.
- The Streamlit app runs the same check on load and shows a banner instead of exiting.
- The Phase 0 spike (plan §4) validates GPU offload with `ollama ps` before this UC matters.
- `.env.local` is optional. All settings have defaults (D-09).
- > Playwright coverage: not covered (E2E runs with fake adapters, so no Ollama). Covered by a unit test of `services.health` with an HTTP stub.

---

## UC-02: Ingest a PDF from the CLI

**Goal:** a PDF becomes searchable, with every chunk tied to one page.

**Trigger:** `rag ingest paper.pdf`

```mermaid
sequenceDiagram
  actor U as User
  participant CLI as entrypoints.cli
  participant ING as services.ingest
  participant PDF as adapters.pdf_pymupdf
  participant CH as core.chunking
  participant EMB as adapters.embed_ollama
  participant OL as Ollama
  participant ST as store_chroma

  U->>CLI: rag ingest paper.pdf
  CLI->>ING: ingest(path)
  ING->>ING: check size under 50 MB
  ING->>ING: sha256(bytes) gives doc_id
  ING->>ST: has_doc(doc_id)
  alt already indexed
    ST-->>ING: true
    ING-->>CLI: IngestResult Duplicate
    CLI-->>U: already indexed, nothing written
  else new document
    ST-->>ING: false
    ING->>PDF: load(path)
    alt encrypted or corrupt
      PDF-->>ING: UnreadablePdfError
      ING-->>CLI: error
      CLI-->>U: Cannot read this PDF, exit 1
    else over 500 pages
      PDF-->>ING: PdfTooLargeError
      CLI-->>U: PDF exceeds 500 pages, exit 1
    else no page has usable text
      PDF-->>ING: ScannedPdfError
      CLI-->>U: This PDF appears to be scanned, OCR not supported, exit 1
    else some pages have text (textless pages are skipped and listed in the result)
      PDF-->>ING: list of Page
      ING->>CH: chunk(pages, cfg)
      CH-->>ING: list of Chunk, each with one page
      loop batches of 32 chunks
        ING->>EMB: embed_batch(texts)
        EMB->>OL: POST /api/embed
        OL-->>EMB: vectors
        EMB-->>ING: vectors
        ING-->>CLI: progress update
      end
      alt any embed call fails
        ING-->>CLI: OllamaUnavailableError, nothing written
        CLI-->>U: Ingest failed, no data stored, exit 1
      else all vectors ready
        ING->>ST: add(chunks, vectors) once
        ST-->>ING: ok
        ING-->>CLI: IngestResult Indexed
        CLI-->>U: Indexed paper.pdf, P pages, C chunks
      end
    end
  end
```

**Notes:**
- Traces to US-001, US-002, US-007, US-008, US-009 and FR-1 … FR-7.
- All-or-nothing (D-11): the single `add` happens only after all embeddings succeed. If `add` itself fails, `IngestService` calls `delete_doc(doc_id)` as cleanup (architecture §3).
- Duplicate detection is by content hash, so a renamed copy is still a duplicate.
- The size check happens before the hash, so a 2 GB file is never read fully.
- > Playwright coverage: n/a (CLI). Service tests use a fake embedder that fails on call N.

---

## UC-03: Upload PDFs in the Streamlit UI

**Goal:** the User adds PDFs from the browser and sees them listed as indexed.

**Trigger:** the User drops one or more PDFs onto the upload widget.

```mermaid
sequenceDiagram
  actor U as User
  participant BR as Browser
  participant APP as entrypoints.streamlit_app
  participant ING as services.ingest
  participant ST as store_chroma

  U->>BR: drop paper.pdf and scan.pdf
  BR->>APP: file bytes
  loop each uploaded file
    APP->>APP: check magic bytes PDF header
    APP->>APP: write temp file
    APP->>ING: ingest(temp_path, filename)
    alt Indexed
      ING-->>APP: IngestResult Indexed
      APP-->>BR: progress bar to 100 percent, success toast
    else Duplicate
      ING-->>APP: IngestResult Duplicate
      APP-->>BR: info - already indexed
    else ScannedPdfError or other typed error
      ING-->>APP: typed error
      APP-->>BR: error box with actionable message
    end
    APP->>APP: delete temp file
  end
  APP->>ST: list_docs()
  ST-->>APP: documents
  APP-->>BR: sidebar list and document selector refreshed
```

**Notes:**
- Traces to US-012, US-013, FR-6 and FR-19.
- One bad file does not stop the others. The app stays usable after an error.
- Uploaded bytes are not retained after ingest (PRD §8 Privacy).
- > **Playwright coverage:**
  > - `tests/e2e/test_upload_ask.py` (E2E-1) covers the Indexed happy path.
  > - `tests/e2e/test_scanned_pdf.py` (E2E-3) covers the ScannedPdfError branch and checks that a subsequent valid upload succeeds.
  > - The Duplicate branch is pending; add it to the test backlog.

---

## UC-04: Ask a question (core flow, CLI)

**Goal:** the User gets an answer grounded only in retrieved chunks, with validated page citations, or an honest refusal.

**Trigger:** `rag ask "What is the main contribution?" [--doc DOC_ID]`

```mermaid
sequenceDiagram
  actor U as User
  participant CLI as entrypoints.cli
  participant ASK as services.ask
  participant EMB as adapters.embed_ollama
  participant ST as store_chroma
  participant GR as core.grounding
  participant LLM as adapters.llm_ollama
  participant OL as Ollama

  U->>CLI: rag ask question
  CLI->>ASK: ask(question, doc_id)
  ASK->>EMB: embed(question)
  EMB->>OL: POST /api/embed
  OL-->>EMB: vector
  EMB-->>ASK: vector
  ASK->>ST: search(vector, k=4, doc_id filter)
  ST-->>ASK: RetrievedChunks with scores
  ASK->>GR: passes_gate(results, threshold)
  alt no documents or top score below threshold
    GR-->>ASK: false
    ASK-->>CLI: Answer NOT_FOUND, LLM not called
    CLI-->>U: No relevant content found in your documents
  else gate passed
    GR-->>ASK: true
    ASK->>GR: build_prompt(question, chunks)
    GR-->>ASK: prompt with context tags and citation rules
    ASK->>LLM: stream(prompt)
    LLM->>OL: POST /api/chat stream true
    loop tokens
      OL-->>LLM: token
      LLM-->>ASK: token
      ASK-->>CLI: token
      CLI-->>U: print token
    end
    ASK->>GR: validate_citations(full_text, chunks)
    alt model output is NOT_FOUND
      GR-->>ASK: NOT_FOUND
    else all cited pages in retrieved chunks
      GR-->>ASK: ANSWERED with citations
    else invalid page or zero citations
      GR-->>ASK: UNVERIFIED with invalid pages
    end
    ASK-->>CLI: Answer with status, citations, chunks
    CLI-->>U: status line, cited pages, chunk table
  end
```

**Notes:**
- Traces to US-003, US-004, US-005, US-006 and FR-8 … FR-13.
- The three grounding layers (D-08) are all visible here. Layer 1 (the gate) guarantees zero LLM calls on the NOT_FOUND path.
- Single-turn (D-12): no history is sent to the model.
- If the stream drops mid-answer, the partial text is returned as `UNVERIFIED` with "generation interrupted" (architecture §3).
- Prompt injection inside chunk text is framed as data by `build_prompt`. Any fabricated citation is caught by validation (R4).
- > Playwright coverage: n/a (CLI). Unit tests cover every `alt` branch, and the `-m ollama` smoke test runs one real in-scope and one out-of-scope question.

---

## UC-05: Ask a question in the Streamlit UI

**Goal:** the same as UC-04, but shown visually with a streamed answer, status badge, and retrieved chunks.

**Trigger:** the User types a question and clicks **Ask**.

```mermaid
sequenceDiagram
  actor U as User
  participant BR as Browser
  participant APP as entrypoints.streamlit_app
  participant ASK as services.ask

  U->>BR: choose document or All documents
  U->>BR: type question, click Ask
  BR->>APP: rerun with question and doc_id
  APP->>ASK: ask(question, doc_id)
  alt NOT_FOUND from gate
    ASK-->>APP: Answer NOT_FOUND
    APP-->>BR: grey badge and No relevant content found in your documents
  else gate passed
    loop streamed tokens via st.write_stream
      ASK-->>APP: token
      APP-->>BR: append token
    end
    ASK-->>APP: final Answer
    alt ANSWERED
      APP-->>BR: green ANSWERED badge and cited pages
    else UNVERIFIED
      APP-->>BR: amber badge with warning icon and invalid pages listed
    else NOT_FOUND from model
      APP-->>BR: grey badge and not found message
    end
    APP-->>BR: expander Retrieved chunks with filename, page, score, text
  end
  APP->>APP: append Q and A to session history, display only
```

**Notes:**
- Traces to US-012, US-013, FR-12, FR-13 and FR-19.
- Badges use text and an icon as well as colour (accessibility, PRD §7).
- Chunk text is rendered with `st.text`, never as HTML (architecture §10).
- If Ollama is down: an error banner from `OllamaUnavailableError`, and the page stays interactive.
- > **Playwright coverage:**
  > - `tests/e2e/test_upload_ask.py` (E2E-1) covers the ANSWERED path: streamed text, green badge, `[p. N]`, and the chunks panel containing page N.
  > - `tests/e2e/test_not_found.py` (E2E-2) covers the NOT_FOUND gate path.
  > - The UNVERIFIED path is pending; add it with a fake-LLM variant that emits an invalid page.

---

## UC-06: List and delete indexed documents

**Goal:** the User sees what is indexed and removes a Document completely.

**Trigger:** `rag list`, then `rag delete DOC_ID`

```mermaid
sequenceDiagram
  actor U as User
  participant CLI as entrypoints.cli
  participant ING as services.ingest
  participant ST as store_chroma

  U->>CLI: rag list
  CLI->>ST: list_docs()
  ST-->>CLI: doc_id, filename, page_count, chunk_count
  CLI-->>U: table of documents
  U->>CLI: rag delete DOC_ID
  CLI->>ING: delete(doc_id)
  ING->>ST: has_doc(doc_id)
  alt not found
    ST-->>ING: false
    ING-->>CLI: DocumentNotFoundError
    CLI-->>U: Document not found, exit 1
  else found
    ST-->>ING: true
    ING->>ST: delete_doc(doc_id) by metadata filter
    ST-->>ING: ok
    CLI-->>U: Deleted filename
  end
```

**Notes:**
- Traces to US-011 and FR-14.
- `list_docs` is derived from chunk metadata. There is no separate registry in v1 (architecture §2 MVP simplification).
- A short `doc_id` prefix (12 hex characters) is accepted if it is unambiguous.
- > Playwright coverage: n/a (CLI only in MVP). Delete from the UI is not in scope.

---

## UC-07: Run an evaluation and compare configurations

**Goal:** the User measures retrieval and grounding quality and compares settings.

**Trigger:** `rag eval --set chunk_size=300 --set score_threshold=0.45`

```mermaid
sequenceDiagram
  actor U as User
  participant CLI as entrypoints.cli
  participant EV as services.eval
  participant ASK as services.ask
  participant EM as core.eval

  U->>CLI: rag eval with overrides
  CLI->>EV: run(golden.yaml, overrides)
  Note over EV: Settings rebuilt with overrides
  opt chunk_size or overlap changed
    EV->>EV: re-ingest golden PDFs into a temporary collection
  end
  loop each golden item
    EV->>ASK: ask(question, doc)
    alt success
      ASK-->>EV: Answer with chunks, status, latency
    else error
      ASK-->>EV: error recorded as miss
    end
  end
  EV->>EM: hit_at_k, citation_validity, refusal_correctness, percentile
  EM-->>EV: metrics
  EV->>EV: write eval results JSON with timestamp and config hash
  EV-->>CLI: EvalReport
  CLI-->>U: table with hit at 4, citation validity, refusal, latency p50 p95
```

**Notes:**
- Traces to US-015, FR-17, D-13 and plan M1.5.
- Chunking overrides need re-ingesting. Eval uses a temporary collection so the user's main index is untouched.
- Metrics are binary and page-based (no LLM-as-judge), so runs are comparable.
- The North Star metric (citation validity) is reported here (plan §6).
- > Playwright coverage: n/a.

---

## UC-08: Diagnose a slow answer with traces

**Goal:** the User finds which pipeline stage is slow.

**Trigger:** an ask feels slow, so the User enables OTLP export and opens Jaeger.

```mermaid
sequenceDiagram
  actor U as User
  participant CLI as entrypoints.cli
  participant ASK as services.ask
  participant OT as OTel SDK
  participant JG as Jaeger

  U->>U: docker run jaegertracing all-in-one
  U->>CLI: set OTEL_EXPORTER_OTLP_ENDPOINT then rag ask question
  CLI->>ASK: ask(question)
  Note over ASK,OT: spans ask, embed_query, vector_search, gate, llm_generate, validate_citations
  ASK->>OT: start and end spans with attributes top_score, k, tokens
  OT->>JG: OTLP batch export, async
  U->>JG: open 127.0.0.1 port 16686
  JG-->>U: waterfall shows llm_generate dominates
```

**Notes:**
- Traces to US-016 and FR-18.
- Without OTLP configured, spans go to the console exporter.
- Span attributes carry metadata only. Question and answer text appear only with `RAG_DEBUG=1` (D-15).
- Logs share the `request_id` with the trace for correlation.
- > Playwright coverage: n/a.

---

## UC-09: CI validates a push

**Goal:** every push proves lint, types, unit tests, and E2E still pass.

**Trigger:** `git push` to any branch or a PR to `main`.

```mermaid
sequenceDiagram
  actor U as User
  participant GH as GitHub Actions
  participant PW as Playwright Chromium
  participant APP as streamlit_app fake mode

  U->>GH: git push
  GH->>GH: uv sync
  GH->>GH: ruff check
  GH->>GH: mypy strict
  GH->>GH: lint-imports core contract
  GH->>GH: pytest unit, not integration, not ollama
  GH->>APP: start Streamlit with RAG_ADAPTERS fake
  GH->>PW: pytest tests e2e
  PW->>APP: E2E-1, E2E-2, E2E-3
  alt all green
    GH-->>U: check passed
  else any step fails
    GH-->>U: check failed with logs
  end
```

**Notes:**
- Traces to US-014, US-017 and FR-16, FR-20.
- CI never needs Ollama or a GPU. Real-model checks are the manual `-m ollama` smoke test (plan M1.2 and slice exits).
- R11 (fakes drift) is mitigated by adapter contract tests run locally with `-m integration`.
- > Playwright coverage: runs all E2E specs.

---

## UC-10: Ask from Claude Code via MCP

**Phase 3 — not in MVP.**

**Goal:** Claude Code queries the User's indexed PDFs as a tool.

**Trigger:** inside Claude Code, the User asks something that invokes the `ask` MCP tool.

```mermaid
sequenceDiagram
  actor U as User
  participant CC as Claude Code
  participant MCP as entrypoints.mcp_server
  participant ASK as services.ask

  U->>CC: what does my paper say about benchmarks
  CC->>MCP: tool call ask with question
  MCP->>ASK: ask(question)
  ASK-->>MCP: Answer with status, citations, chunks
  alt ANSWERED
    MCP-->>CC: answer text and citations
  else NOT_FOUND or UNVERIFIED
    MCP-->>CC: status and reason
  end
  CC-->>U: response citing pages
```

**Notes:**
- Traces to FR-24 and plan Phase 3.
- It reuses `AskService` unchanged, which proves the hexagonal boundary (D-10).
- The MCP server runs over stdio locally, so there is no network exposure.
- > Playwright coverage: n/a.
