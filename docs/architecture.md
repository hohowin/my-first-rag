# Architecture — my-first-rag

| Owner | Created | Status |
|---|---|---|
| Maintainer | 2026-11-28 | Draft v1 (Phase 1 / MVP) |

Decision codes (D-xx) refer to the locked decisions in [plan.md](plan.md).

---

## §1 Overview

- **Architecture style:** **Modular monolith, hexagonal (ports and adapters).** There is one user, one developer, a learning goal, and no differing scaling profiles. That makes a single process with hard internal boundaries the simplest design that still lets us swap models and stores (D-10).
- **Deployment model:** No deployable artifact in v1. There are two local processes that share one Python package:
  - the Streamlit app (`127.0.0.1:8501`)
  - the CLI (`rag …`), invoked on demand

  Both talk to a locally running Ollama service. Docker is deferred (D-16).
- **Data tier:**

| Store | Role | Ownership |
|---|---|---|
| Chroma `PersistentClient` at `./data/chroma/`, one collection `chunks` | Chunk text, embeddings, metadata (`doc_id`, `filename`, `page`, `chunk_index`) | `store_chroma` adapter only; reached through `VectorStorePort` |
| `eval/golden.yaml` (git) | Golden questions and expected pages | `eval` service |
| `eval/results/*.json` (git) | Eval run outputs | `eval` service |

  No relational database. The Document list is derived from chunk metadata.
- **External services:** Ollama (local, `127.0.0.1:11434`) serves the LLM `qwen3:4b-instruct` and the embedding model `bge-m3` (on the CPU; D-04). Jaeger (optional, local) receives OTLP traces. There is no cloud dependency.
- **Locked stack decisions:** D-03, D-04, D-07, D-09, D-16.

---

## §2 Modules and Capability Mapping

| # | Name | Capabilities owned | Data owned | Depth |
|---|---|---|---|---|
| 1 | `core.models` | `Document`, `Page`, `Chunk`, `RetrievedChunk`, `Citation`, `Answer`, `AnswerStatus`, typed errors (`ScannedPdfError`, `PdfTooLargeError`, `UnreadablePdfError`, `OllamaUnavailableError`, `ModelMissingError`, `DocumentNotFoundError`) | — (value objects) | shallow |
| 2 | `core.ports` | `PdfLoaderPort`, `EmbedderPort`, `VectorStorePort`, `LLMPort` (Protocols) | — | shallow (contracts) |
| 3 | `core.chunking` | `chunk(pages, cfg) -> list[Chunk]`: page-aware recursive split, overlap, fragment merge | — | **deep** |
| 4 | `core.grounding` | `passes_gate()`, `build_prompt()`, `validate_citations()` → `AnswerStatus` | — | **deep** |
| 5 | `core.eval` | `hit_at_k()`, `citation_validity()`, `refusal_correctness()`, `percentile()` | — | **deep** (small but exact) |
| 6 | `services.ingest` | `IngestService.ingest(path) -> IngestResult`: validate → hash → dedupe → load → chunk → embed all → add | — (via ports) | deep (orchestration and all-or-nothing) |
| 7 | `services.ask` | `AskService.ask(question, doc_id?) -> AnswerStream`: embed → search → gate → prompt → stream → validate | — (via ports) | deep (orchestration) |
| 8 | `services.eval` | `EvalService.run(golden, overrides) -> EvalReport` | `eval/results/` | shallow |
| 9 | `services.health` | `check() -> HealthReport` (Ollama reachable, models present) | — | shallow |
| 10 | `adapters.pdf_pymupdf` | `PdfLoaderPort` implementation: per-page text, page count, encryption check | — | shallow |
| 11 | `adapters.embed_ollama` | `EmbedderPort` implementation: batch embed via `ollama.embed` | — | shallow |
| 12 | `adapters.llm_ollama` | `LLMPort` implementation: `stream(prompt) -> Iterator[str]`, `num_ctx` capped | — | shallow |
| 13 | `adapters.store_chroma` | `VectorStorePort` implementation: `add`, `search`, `delete_doc`, `list_docs`, `has_doc` | Chroma collection `chunks` | shallow |
| 14 | `adapters.fakes` | Fake embedder (hash → vector), fake LLM (canned cited answer), in-memory store | — | shallow |
| 15 | `entrypoints.cli` | Typer commands `ingest`, `ask`, `list`, `delete`, `eval` | — | shallow |
| 16 | `entrypoints.streamlit_app` | Upload, selector, streaming answer, status badge, chunks panel | Streamlit session state (UI history only) | shallow |
| 17 | `config` / `bootstrap` | `Settings` (pydantic-settings); composition root wiring real or fake adapters (`RAG_ADAPTERS`) | — | shallow |

**Dependency rule:** `entrypoints → bootstrap → services → core`, and `adapters → core`. `core` imports nothing from `services`, `adapters`, `entrypoints`, or any I/O library. This is enforced by `ruff` rule `TID251` (banned imports in `src/rag/core/`) plus an import-linter contract.

### MVP simplification

| Component | MVP (ship this) | Phase 2 upgrade |
|---|---|---|
| Retrieval | Dense vector top-k only (Phase 2: hybrid BM25 + vector is the default, D-18) | Cross-encoder reranker (Task 19–21) |
| Conversation | Single-turn | Query-rewriting multi-turn |
| Document registry | Derived from Chroma metadata | SQLite registry if more doc metadata is needed |
| MCP surface | — | `entrypoints.mcp_server` reusing the same services |
| Packaging | `uv run` locally | Docker image built locally and pushed to Docker Hub (CLAUDE.md §7) |

**Net effect:** 17 modules in one package. There are two entrypoints and one external process (Ollama).

```mermaid
graph TD
  User((User))
  subgraph Process["Python package src/rag (one process per entrypoint)"]
    UI[entrypoints.streamlit_app]
    CLI[entrypoints.cli]
    BOOT[bootstrap + config]
    ING[services.ingest]
    ASK[services.ask]
    EV[services.eval]
    HL[services.health]
    subgraph Core["core (pure, no I/O)"]
      CH[chunking]
      GR[grounding]
      EVC[eval metrics]
      PT[ports + models]
    end
    PDF[adapters.pdf_pymupdf]
    EMB[adapters.embed_ollama]
    LLM[adapters.llm_ollama]
    ST[adapters.store_chroma]
  end
  OLL[(Ollama 127.0.0.1:11434<br/>qwen3:4b-instruct · bge-m3)]
  DB[(Chroma ./data/chroma)]
  JG[(Jaeger optional)]

  User --> UI
  User --> CLI
  UI --> BOOT
  CLI --> BOOT
  BOOT --> ING & ASK & EV & HL
  ING --> CH
  ASK --> GR
  EV --> EVC
  ING & ASK & EV --> PT
  PDF & EMB & LLM & ST -. implement .-> PT
  EMB --> OLL
  LLM --> OLL
  HL --> OLL
  ST --> DB
  Process -. OTLP .-> JG
```

---

## §3 Integration Patterns Per Interaction

| Pattern | When to use |
|---|---|
| `Direct call` | In-process call between modules |
| `Sync HTTP` | Request/response to the local Ollama REST API |
| `Sync HTTP (streaming)` | Ollama `/api/chat` with `stream=true`, chunked token delivery |
| `Embedded library` | Chroma `PersistentClient`, file-backed, same process |

| Interaction | From → To | Pattern | Why this pattern |
|---|---|---|---|
| A. Run command / click | entrypoints → services | Direct call | Same process; services are plain classes |
| B. Chunk, gate, validate | services → core | Direct call | Pure functions; no boundary cost |
| C. Embed chunks / question | `embed_ollama` → Ollama | Sync HTTP, batched (32 texts per call) | The caller needs vectors before it can proceed |
| D. Generate answer | `llm_ollama` → Ollama | Sync HTTP (streaming) | Gives token-by-token UX on a slow GPU (D-12) |
| E. Store / search / delete | `store_chroma` → Chroma | Embedded library | No server to run; persistence included (D-07) |
| F. Health check | `services.health` → Ollama `/api/tags` | Sync HTTP, 2 s timeout | Fail fast with an actionable message (D-11) |
| G. Export traces | OTel SDK → console / Jaeger | Async batch exporter | Must never block the request path |

### Failure handling on critical paths

| Path | Failure mode | Behaviour |
|---|---|---|
| Ingest → embed (C) | Ollama down or timeout mid-batch | Abort; nothing written (all-or-nothing); raise `OllamaUnavailableError` → "start `ollama serve`" |
| Ingest → store (E) | Chroma write error | Best-effort `delete_doc(doc_id)` cleanup, then re-raise; log `ingest_failed` |
| Ingest → PDF load | Encrypted, corrupt, scanned, or oversized | Typed error before any embedding; nothing written |
| Ask → embed (C) | Ollama down | `OllamaUnavailableError`; UI shows the banner; no partial answer |
| Ask → generate (D) | Stream drops mid-answer | Show the partial text marked `UNVERIFIED` with "generation interrupted" |
| Ask → generate (D) | Model output has no or invalid citations | `UNVERIFIED` with ⚠️; never silently shown as grounded |
| Ask → search (E) | Collection empty | `NOT_FOUND` ("No documents indexed"); LLM not called |
| Timeouts | Ollama hangs | httpx timeout: connect 2 s, read 120 s for generate and 60 s for embed |

### Integration critical path — Ask

```mermaid
graph LR
  Q[question] -->|direct| ASK[AskService]
  ASK -->|HTTP embed| OLL1[Ollama embed]
  OLL1 -->|vector| ASK
  ASK -->|embedded query top-k=4| CH[(Chroma)]
  CH -->|chunks + scores| ASK
  ASK -->|direct| GATE{grounding.passes_gate}
  GATE -->|below threshold| NF[Answer NOT_FOUND]
  GATE -->|pass| PR[grounding.build_prompt]
  PR -->|HTTP stream| OLL2[Ollama qwen3:4b-instruct]
  OLL2 -->|tokens| UI[UI / CLI stream]
  OLL2 -->|full text| VAL[grounding.validate_citations]
  VAL --> ANS[Answer ANSWERED / UNVERIFIED / NOT_FOUND]
```

---

## §4 Event Catalog

> Not applicable. There is no event broker in this design. All flows are synchronous, in-process orchestration.

---

## §5 Event Sourcing and CQRS — Scope and Rationale

- **Event sourcing:** none. State is a derived index that can always be rebuilt from the source PDFs, so an event log adds nothing.
- **CQRS:** none as a pattern. Ingest (write) and ask (read) are already separate services over the same store. Separate read models would be over-engineering for a single user.
- **Why this is right now:** the only durable state is a rebuildable cache. The complexity budget goes to grounding and eval, which are the learning goals.

### Primary lifecycle — one Ask

```mermaid
stateDiagram-v2
  [*] --> Received
  Received --> Retrieving: embed question
  Retrieving --> NotFound: no docs / top score < threshold
  Retrieving --> Generating: gate passed
  Generating --> Validating: stream complete
  Generating --> Unverified: stream interrupted
  Validating --> Answered: all citations valid
  Validating --> Unverified: invalid page / zero citations
  Validating --> NotFound: model said NOT_FOUND
  Retrieving --> Failed: Ollama unavailable
  Generating --> Failed: Ollama unavailable before first token
  NotFound --> [*]
  Answered --> [*]
  Unverified --> [*]
  Failed --> [*]
  note right of Retrieving
    LLM is never called on the NotFound path (D-08 layer 1)
  end note
```

### Document lifecycle — Ingest

```mermaid
stateDiagram-v2
  [*] --> Validating
  Validating --> Rejected: too large / scanned / unreadable
  Validating --> Duplicate: doc_id exists
  Validating --> Chunking
  Chunking --> Embedding
  Embedding --> Failed: embed error (nothing written)
  Embedding --> Storing: all vectors ready
  Storing --> Indexed
  Storing --> Failed: write error (cleanup delete_doc)
  Indexed --> Deleted: rag delete
  Rejected --> [*]
  Duplicate --> [*]
  Failed --> [*]
  Deleted --> [*]
```

**Decision rule:** a flow is orchestrated when one service must enforce an ordering invariant (embed-all-before-write, gate-before-LLM). A flow would be choreographed only when independent consumers react to a fact with no shared invariant. No such flow exists in v1.

---

## §6 Per-Module Rationale

**core.chunking**
- Forces: chunk boundaries decide both retrieval quality and citation accuracy. It is the main experiment knob.
- Alternative: use LangChain `RecursiveCharacterTextSplitter`.
- Rejected: it does not enforce page boundaries or carry page metadata natively. Writing our own (~80 lines) is the learning goal and keeps `core` dependency-free.

**core.grounding**
- Forces: "never answer without retrieved context" must be testable without a model.
- Alternative: rely on the prompt alone.
- Rejected: 4B models drift from instructions. Only code-level gate and validation give guarantees we can test.

**core.eval**
- Forces: metrics must be exact and repeatable to compare configs.
- Alternative: LLM-as-judge (e.g. RAGAS).
- Rejected: on a local 4B model the judge is noisier than the system under test. Binary page-based metrics are deterministic.

**services.ingest / services.ask**
- Forces: these hold the orchestration invariants (all-or-nothing, gate before LLM) and depend only on ports.
- Alternative: put the logic in entrypoints.
- Rejected: CLI and Streamlit would duplicate it, and tests would need a UI.

**adapters (pdf / embed / llm / store)**
- Forces: every I/O library is isolated behind a port, so swapping models or stores is a one-file change.
- Alternative: use LangChain or LlamaIndex abstractions.
- Rejected: they hide exactly the mechanics we want to learn, and their dependencies are heavy.

**adapters.fakes**
- Forces: fast, deterministic tests and E2E without a GPU.
- Alternative: mock with `unittest.mock`.
- Rejected: mocks couple tests to call shapes. Fakes behave like real adapters and are reused by E2E.

**entrypoints.cli / streamlit_app**
- Forces: the CLI enables scripting and eval; Streamlit provides the visual experience (D-02).
- Alternative: Streamlit only.
- Rejected: a second adapter proves `core` is UI-agnostic, and eval needs a headless runner.

**bootstrap**
- Forces: there must be a single composition root, so wiring is never scattered.
- Alternative: a DI framework.
- Rejected: about 30 lines of explicit wiring is clearer than a framework at this size.

---

## §7 Integration Pattern Decisions and Rationale

- **A/B — Direct call.**
  - Forces: same process, same package.
  - Alternative: a local FastAPI backend that Streamlit calls over HTTP.
  - Why rejected: it adds a second process and a serialization layer for one user with no benefit. If MCP or remote access arrive (Phase 2), an API adapter can wrap the same services.
- **C — Sync batched embed.**
  - Forces: ingest must complete before the Document is usable.
  - Alternative: a background job queue.
  - Why rejected: a single user and ≤ 500 pages mean a progress bar is enough. A queue adds state and failure modes.
- **D — Streaming generate.**
  - Forces: 15–25 tokens/s on a 1650 Ti, so a 300-token answer takes about 15 s.
  - Alternative: blocking call, then validate.
  - Why rejected: staring at a blank screen for 15 s is poor UX. Validating after the stream gives the same guarantee.
- **E — Embedded Chroma.**
  - Forces: zero ops.
  - Alternative: Chroma server mode or Qdrant in Docker.
  - Why rejected: there is no concurrent access need. Docker is deferred.
- **F — Health check with a short timeout.**
  - Forces: the most likely failure is "Ollama not running".
  - Alternative: let the first call fail.
  - Why rejected: the error would surface mid-ingest with a confusing stack trace.
- **G — Async trace export.**
  - Forces: observability must not add latency.
  - Alternative: synchronous `SimpleSpanProcessor`.
  - Why rejected: it blocks on the exporter. `BatchSpanProcessor` is used for OTLP, and simple processing only for the console in dev.

---

## §8 Orchestration vs Choreography Deep Dive

**Decision rule:** orchestrate when a single owner must enforce order or atomicity across steps. Choreograph when independent consumers react to a completed fact and can each fail and retry alone. When both could fit, prefer orchestration until a second independent consumer appears.

**What we orchestrate**

1. **Ingest** — owner `IngestService`
   1. Check size and page limits.
   2. Compute SHA-256 → `doc_id`.
   3. `store.has_doc(doc_id)` → return `Duplicate`.
   4. `loader.load(path)` → pages; reject if scanned.
   5. `chunk(pages, cfg)`.
   6. `embedder.embed_batch(texts)` for **all** chunks.
   7. `store.add(chunks, vectors)` once.

   Why mandatory: the all-or-nothing invariant (FR-7). Failure: abort before step 7; on a step-7 error, run `delete_doc` cleanup.
2. **Ask** — owner `AskService`
   1. Embed the question.
   2. `store.search(vec, k, doc_id?)`.
   3. `passes_gate(results, threshold)`, or else `NOT_FOUND`.
   4. `build_prompt`.
   5. `llm.stream(prompt)`, yielding tokens to the caller.
   6. `validate_citations(full_text, results)`, giving the final `Answer`.

   Why mandatory: the gate must precede the LLM (D-08). Failure: raise typed errors; never return an ungated answer.
3. **Eval** — owner `EvalService`. For each golden item it calls `AskService`, collects results, then computes `core.eval` metrics. Failure: a per-item error is recorded as a miss, and the run continues.

**What we choreograph:** nothing in v1.

**Hybrid boundary:** not applicable. There are no external event consumers. If an MCP adapter or a "document indexed" notification is added later, `IngestService` would emit a `DocumentIndexed.v1` fact after step 7 while staying the orchestrator internally.

```mermaid
graph TD
  ORCH[IngestService orchestrator] -->|1-5| CORE[core.chunking]
  ORCH -->|6| EMB[EmbedderPort]
  ORCH -->|7| ST[VectorStorePort]
  ORCH -. future: DocumentIndexed.v1 .-> FUT[future consumers e.g. MCP notifier]
```

| Pattern | Typical failure mode | Mitigation in this design |
|---|---|---|
| Orchestration | God-service creep | Services only sequence calls; all logic lives in `core` functions |
| Orchestration | Partial writes | Single batched `add` after all embeddings; cleanup on failure |
| Choreography | (not used) | — |

**When to revisit:** introduce events only when a second, independent reaction to `DocumentIndexed` appears (e.g. building a BM25 index or a notification) and it must not block ingest.

---

## §9 Tech Stack and Rationale

**Defaults (whole application)**

| Concern | Choice |
|---|---|
| Language / runtime | Python 3.12, `uv` + `pyproject.toml` + `uv.lock` |
| UI | Streamlit (bound to `127.0.0.1`) |
| CLI | Typer + `rich` progress |
| PDF | PyMuPDF (`pymupdf`) |
| LLM / embeddings | Ollama via the official `ollama` Python client; `qwen3:4b-instruct` Q4, `bge-m3` |
| Vector store | `chromadb` `PersistentClient`, cosine space |
| Config / validation | `pydantic` v2 models, `pydantic-settings` (`.env.local`) |
| Logging | `structlog` JSON, `request_id` contextvar |
| Tracing | `opentelemetry-sdk`; console exporter, OTLP gRPC when configured |
| Lint / types / tests | `ruff` (incl. `TID251` banned imports for `core`), `mypy --strict`, `pytest`, `pytest-playwright` |
| Boundary enforcement | `import-linter` contract: `rag.core` independent of `rag.adapters`, `rag.services`, `rag.entrypoints` |
| CI | GitHub Actions |
| Secrets | None required in v1; `.env.local` gitignored |
| Container | None in v1 |

| # | Module | Frontend | Backend | Data | Notable choices and rationale |
|---|---|---|---|---|---|
| 3 | core.chunking | n/a | pure Python | n/a | Token counting via a pluggable `count_tokens` callable (default: chars/4 approximation) keeps `core` free of tokenizer I/O. See PRD OQ-4 |
| 13 | store_chroma | n/a | chromadb | Chroma | `hnsw:space=cosine`; score = `1 - distance` so the gate threshold reads intuitively |
| 12 | llm_ollama | n/a | ollama | n/a | `options={"num_ctx": 8192, "temperature": 0.1}` gives low-variance, citation-friendly output |
| 16 | streamlit_app | Streamlit | — | session_state | `st.write_stream` for tokens; `st.cache_resource` for the bootstrap container |

**Alternatives explicitly rejected**

- Microservices or separate API backend: one user, one process; the extra hop adds nothing.
- LangChain / LlamaIndex: they hide the mechanics being learned and bring heavy transitive dependencies.
- FAISS: no metadata, delete, or persistence without hand-rolling them.
- pgvector / Qdrant: they need a server or Docker; unjustified at ≤ 20k chunks.
- Cloud LLM (Claude / OpenAI): rejected in D-03 for privacy and cost. It can be re-added as an `LLMPort` adapter.
- `bge-m3` embeddings: about 1.2 GB VRAM competes with the LLM on 4 GB. Deferred until Chinese support is needed.
- `qwen3:8b`: spills to CPU on 4 GB VRAM, which is too slow. It stays as a config fallback.
- pypdf: weaker layout handling and slower than PyMuPDF.
- Gradio / React frontend: Streamlit is the fastest path to a working UI for a Python learner.
- LLM-as-judge eval: too noisy with local models.

---

## §10 Security Measures

**Baseline controls**

- **External boundary:** none public. Streamlit (`server.address=127.0.0.1`) and Ollama (`OLLAMA_HOST=127.0.0.1`) listen on localhost only. No auth, because there is a single OS user (D-01).
- **Input validation:**
  - Uploads must be `.pdf` with the `%PDF-` magic bytes and within the size and page limits.
  - Config is validated by pydantic.
  - CLI paths are resolved and must be existing files.
- **PDF handling:** PyMuPDF is used for text extraction only. Embedded JavaScript, attachments, and links are never executed or followed. Uploaded bytes are written to a temp file that is deleted after ingest.
- **Prompt injection:** PDF text is wrapped in `<context>` tags, and the system prompt declares it data-only. Citation validation is the second line of defence. Model output is rendered as plain markdown with HTML disabled (`unsafe_allow_html=False`).
- **Output encoding:** chunk text in the UI is rendered with `st.text` / `st.code`, never as HTML.
- **Logging hygiene:** only metadata is logged (doc_id, page, scores, latency, counts). Question and answer text is logged only with `RAG_DEBUG=1`.
- **Secrets:** none needed. `.env.local` and `data/` are gitignored.
- **Dependency hygiene:** `uv.lock` committed; Dependabot or `uv lock --upgrade` reviewed monthly.
- **Rate limiting / audit logging:** not applicable (single local user).

| # | Module | Authn | Authz | Data at rest | Boundary-specific threats and controls |
|---|---|---|---|---|---|
| 1 | streamlit_app | OS user / localhost | All actions | — | Malicious PDF upload → magic-byte, size, and page checks; XSS via chunk text → no unsafe HTML |
| 2 | cli | OS user | All actions | — | Path traversal is irrelevant (the user's own files); resolve paths and fail on missing files |
| 3 | services.ask + core.grounding | in-process | — | — | **Prompt injection from PDF content** → context tags, data-not-instructions prompt, citation validation, `UNVERIFIED` flag |
| 4 | adapters.pdf_pymupdf | in-process | — | — | Malformed PDF crashing the parser → catch everything as `UnreadablePdfError`; page cap bounds memory |
| 5 | adapters.store_chroma | in-process | — | Plain files in `./data/chroma` (OS file permissions) | Accidental commit of document content → `data/` in `.gitignore` |
| 6 | Ollama | localhost | — | Model files | Exposure on LAN → keep the default `127.0.0.1`; never set `OLLAMA_HOST=0.0.0.0` |

**Trust zones**
1. **User files** (untrusted content): PDFs.
2. **Application process** (trusted code): the `rag` package, Streamlit, and the CLI.
3. **Local services** (trusted, localhost): Ollama and the Chroma files.
4. **Model output** (untrusted text): treated like user content, so it is validated and never executed.

**Cross-cutting controls tied to FRs**
- Size, page, and scanned checks → FR-6
- All-or-nothing ingest → FR-7
- Retrieval gate → FR-9
- Context-tagged prompt → FR-10
- Citation validation → FR-12
- Health check → FR-15
- Content-free logging → FR-18
- Localhost binding → FR-19

**Threats explicitly accepted as MVP risk**
- A sophisticated prompt injection may still steer a 4B model within the cited pages. Accepted for v1 (personal documents); revisit before any multi-user phase (plan R4).
- PyMuPDF CVEs on hostile PDFs: accepted because the user only ingests PDFs they chose. Keep the dependency updated.
- Concurrent ingest of the same file (two tabs, or CLI and UI at once): both embed it, and the second write is reported as `already indexed`. If the second write also fails part-way, its cleanup deletes by `doc_id` and can remove the first, complete copy; re-uploading restores it. Accepted for a single-user local app (decided 2026-11-29); a cross-process lock per `doc_id` is the fix if this ever matters.
- No encryption at rest for `./data/chroma`: relies on OS disk encryption (BitLocker).

---

## §11 Tests to Invest In

1. **`core.chunking` property and edge tests.**
   - What they check: no cross-page chunk, overlap respected, fragment merge, empty pages, a single huge paragraph.
   - What a pass proves: every citation can map to exactly one page.
2. **`core.grounding` branch coverage.**
   - What they check: gate below and above threshold; citation parse variants (`[p. 3]`, `[p. 3, 5]`, `[pp. 3–5]`); invalid page → `UNVERIFIED`; zero citations → `UNVERIFIED`; `NOT_FOUND` literal.
   - What a pass proves: no ungrounded answer can be labelled `ANSWERED`.
3. **`AskService` gate invariant.**
   - What it checks: with a fake LLM that counts calls, a below-threshold query makes zero LLM calls.
   - What a pass proves: D-08 layer 1 holds in code, not just in the prompt.
4. **`IngestService` atomicity and idempotency.**
   - What they check: a fake embedder that fails on call N leaves zero chunks stored; re-ingesting the same bytes, even under a new filename, makes no store writes.
   - What a pass proves: there are never partial or duplicate Documents.
5. **`core.eval` metrics.**
   - What they check: hand-computed fixtures.
   - What a pass proves: metric changes between runs reflect the system, not metric bugs.
6. **Adapter contract tests (`-m integration`).**
   - What they check: the same contract suite runs against the fake store and `store_chroma` (add, search order, filter by doc_id, delete); PyMuPDF runs on fixture PDFs (text, scanned, encrypted).
   - What a pass proves: the fakes are faithful, so fake-mode tests and E2E are meaningful.
7. **Playwright E2E (Streamlit, `RAG_ADAPTERS=fake`).**
   - **E2E-1 `tests/e2e/test_upload_ask.py`:** upload a fixture PDF, ask a question, then check for streamed answer text, an `ANSWERED` badge, a `[p. N]` citation, and a chunks panel containing page N. Proves the browser → Streamlit → services → core → fake adapters → store round-trip is wired.
   - **E2E-2 `tests/e2e/test_not_found.py`:** ask an out-of-scope question, then check for the `NOT_FOUND` message and no answer text. Proves the gate is visible end-to-end.
   - **E2E-3 `tests/e2e/test_scanned_pdf.py`:** upload an image-only PDF, then check the error message and that the app is still usable (a second, valid upload succeeds). Proves error paths don't crash the UI.
8. **Ollama smoke (`-m ollama`, manual).**
   - What it checks: one real ingest and ask with `qwen3:4b-instruct`.
   - What a pass proves: the real models follow the citation format at least once. Run before each slice exit.

---

## §12 Diagrams

| Diagram | Location | Description |
|---|---|---|
| Module topology | this doc §2 | Modules, ports, adapters, external services |
| Ask critical path | this doc §3 | Embed → search → gate → generate → validate |
| Ask lifecycle | this doc §5 | Status state machine |
| Ingest lifecycle | this doc §5 | Document state machine |
| Orchestration | this doc §8 | Ingest orchestrator and future event hook |
| Sequence flows | [use-cases.md](use-cases.md) | Per-actor sequence diagrams |

No PlantUML files. Mermaid only (CLAUDE.md §2).

---

## §13 Related Artifacts

- [prd.md](prd.md) — requirements and user stories
- [plan.md](plan.md) — phase plan, decision log, risk register
- [use-cases.md](use-cases.md) — end-to-end flows
- [deliverables.md](deliverables.md) — per-slice deliverables
- [../tasks/todo.md](../tasks/todo.md) — task breakdown
