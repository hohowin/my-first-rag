# Plan — my-first-rag

| Owner | Created | Status |
|---|---|---|
| Maintainer | 2026-11-28 | Draft v1 |

> *"Ask your PDFs. Get the page, not a guess."*

---

## §1 Vision

- **Long-term vision:** a private, local-first document Q&A assistant that you understand end to end. Every answer is grounded and cited, and every retrieval change is measured.
- **Expansion axes:**
  - **Width:** more document types and languages (scanned PDFs via OCR, Chinese via `bge-m3`, other formats) and more surfaces (MCP server for Claude Code).
  - **Depth:** better retrieval and conversation (hybrid search, reranking, multi-turn query rewriting, stronger models).
- **v1 wedge:** single-user, local, text-based English PDFs → cited answers via Streamlit and CLI, with three-layer grounding and a golden-set eval.

---

## §2 Core Architecture Principles

Not applicable. There are no planned vertical expansion axes that need generic naming (CLAUDE.md §2: no abstractions for one-off use). Swappability is handled by ports (`LLMPort`, `EmbedderPort`, `VectorStorePort`, `PdfLoaderPort`); see [architecture.md §2](architecture.md).

---

## §3 Locked Decisions

| # | Decision | Lock |
|---|----------|------|
| D-01 | Purpose and scope: learning / personal use, single user, local only, no auth | Locked |
| D-02 | Surfaces: Streamlit UI + Typer CLI; MCP deferred to Phase 2 | Locked |
| D-03 | LLM: local via Ollama behind `LLMPort` (no cloud API) | Locked |
| D-04 | Models: `qwen3:4b-instruct` Q4 (Instruct-2507, answers; plain `qwen3:4b` is the Thinking-2507 build and cannot disable thinking, changed 2026-11-29) + `bge-m3` (embeddings, on the CPU via `RAG_EMBED_ON_CPU`; changed 2026-11-30 from `nomic-embed-text` after Task 29: it meets the Phase 1 targets on the Chinese subset where nomic misses citation validity, and ties or beats nomic on English v2, at about +8 s p50 ask latency and 4× slower ingest), sized for GTX 1650 Ti 4 GB VRAM; names in config. One store holds one embedder's vectors, so switching needs a re-ingest | Locked |
| D-05 | Input: text-based English and Chinese PDFs (Chinese added 2026-11-30, Phase 3); fully scanned PDFs rejected, textless pages in mixed PDFs skipped and listed (2026-11-29); OCR opt-in with `RAG_OCR=on` (PyMuPDF's bundled Tesseract, added 2026-12-01, Task 31), so with it on, scanned pages are read instead of skipped | Locked |
| D-06 | Chunking: page-aware recursive split, no cross-page chunks, ~400 tokens, 15% overlap, configurable | Locked |
| D-07 | Store: Chroma `PersistentClient`, one collection, `doc_id` = SHA-256, metadata filter per document | Locked |
| D-08 | Grounding: score gate (**0.40** for `bge-m3`, set 2026-11-30 by the Task 29 sweep; was 0.55 for `nomic-embed-text`, calibrated 2026-11-29 at 0.45/0.50/0.55/0.60 in `eval/results/`) on the best chunk, then only chunks scoring ≥ the threshold become context (added 2026-11-29) → `[p. N]` prompt → citation validation; statuses `ANSWERED` / `NOT_FOUND` / `UNVERIFIED` | Locked |
| D-09 | Stack: Python 3.12, `uv`, `pymupdf`, `ollama`, `pydantic-settings`, `typer`, `structlog`, `ruff`, `mypy --strict`, `pytest` | Locked |
| D-10 | Architecture style: hexagonal modular monolith `src/rag/{core,services,adapters,entrypoints}` + `bootstrap.py` | Locked |
| D-11 | Ingest: sync with progress; limits 50 MB / 500 pages; all-or-nothing write; typed errors; Ollama health check | Locked |
| D-12 | Conversation: single-turn; streamed answers; validate after the stream | Locked |
| D-13 | Eval: golden set; hit@4 ≥ 80%, citation validity ≥ 90%, refusal ≥ 4/5, latency recorded | Locked |
| D-14 | E2E: `pytest-playwright`, 3 flows, `RAG_ADAPTERS=fake` | Locked |
| D-15 | Security: localhost binding, prompt-injection framing, `data/` gitignored, content-free logs | Locked |
| D-16 | Ops: `structlog` + OTel spans (console / optional Jaeger), GitHub Actions CI, no Docker in v1, no backup (rebuildable) | Locked |
| D-17 | Delivery: vertical slices S1–S5 (= M1.1–M1.5) | Locked |
| D-18 | Retrieval default: hybrid BM25 + vector, fused by RRF (k=60), 20 candidates per retriever, best vector hit always kept so the D-08 gate is unchanged. Approved 2026-11-30 at the M2.1 checkpoint: hit@4 88% → 100%, citation validity and refusal unchanged, no measurable latency cost (`eval/NOTES.md`). `RAG_RETRIEVAL=vector` restores Phase 1 behaviour. Reviewed again in Task 21 with the reranker. | Locked |
| — | Delivery model (MCP/REST), marketplace rollout, supply side, confirm channel, acquisition, business model, pricing | Not applicable (personal learning project) |
| — | Identity / auth, email provider | Not applicable (single local user, D-01) |
| — | Geography / data residency | All data stays on the local machine |
| — | Data retention | Until `rag delete` or `data/` is removed; rebuildable from source PDFs |
| — | Privacy officer | Not applicable (no personal-data processing); the maintainer is the owner |
| — | Naming | `my-first-rag` (repo), `rag` (CLI / package) |

---

## §4 Phase Plan

### Phase 0 — Pre-build spike (½ day)

**Goal:** prove the riskiest assumption, that `qwen3:4b-instruct` on a 4 GB GTX 1650 Ti follows a `[p. N]` citation format at usable speed.

**Scope:**
- Install Ollama, pull the models, run one hand-built prompt with 4 context passages.
- Out of scope: any project code beyond a throwaway script in the scratchpad.

**Steps:**

1. Install Ollama and pull `qwen3:4b-instruct` and `nomic-embed-text`.
   > **Gate ✓** — `ollama list` shows both models; `ollama ps` while generating shows the model mostly on GPU, and eval rate is at least 10 tok/s.
2. Run a manual prompt containing 4 `<context page="N">` passages and a citation instruction, 5 times.
   > **Gate ✓** — ≥ 4/5 outputs contain only `[p. N]` citations drawn from the supplied pages; measured speed ≥ 10 tokens/s.
3. Embed 3 sentences with `nomic-embed-text`.
   > **Gate ✓** — cosine similarity between related sentences > unrelated ones; record the typical score range (input for the D-08 threshold).

**Exit gate:**
- [ ] Spike results (tokens/s, citation compliance, score range) noted in `docs/spike-notes.md`.
- [ ] Decision recorded: stay on `qwen3:4b-instruct`, or switch the default to `qwen3:8b` / another model.

**Anti-gate:** if citation compliance is < 3/5 even with a few-shot example, do not start M1.2 on `qwen3:4b-instruct`. Re-open D-04 first.

---

### Phase 1 — MVP (≈ 2–3 weekends) — Done, approved 2026-11-29

**Goal:** a working, tested, measured local RAG over PDFs through both CLI and Streamlit.

**Scope:**
- Everything in PRD FR-1 … FR-20.
- Out of scope: everything in §10.

#### M1.1 — Walking skeleton (S1)

**Modules in scope:** `core.models`, `core.ports`, `core.chunking`, `services.ingest`, `services.ask` (no gate yet), all four real adapters, `adapters.fakes`, `entrypoints.cli` (`ingest`, `ask`), `config`, `bootstrap`
**Out:** grounding gate and validation, dedupe, limits, UI, eval
**Surface for demo:** terminal: `uv run rag ingest paper.pdf && uv run rag ask "..."`
**Vertical slice proven:** PDF → chunks → vectors → Chroma → retrieval → streamed LLM answer with page refs

**Steps:**

1. Scaffold the project: `pyproject.toml`, `uv` lock, `ruff`/`mypy`/`pytest` config, `src/rag/` layout, `.gitignore` adds `data/` and `.env.local`, import-linter contract for `core`.
   > **Gate ✓** — `uv run ruff check . && uv run mypy . && uv run pytest` all exit 0 on the empty skeleton; `uv run lint-imports` passes.
2. Write failing tests for `chunk()`, then implement it (page-aware, overlap, fragment merge).
   > **Gate ✓** — `uv run pytest tests/core/test_chunking.py` green; the test "no chunk spans two pages" exists.
3. Define ports and models; implement the fakes; write failing `IngestService` and `AskService` tests against the fakes, then implement.
   > **Gate ✓** — `uv run pytest tests/services` green with no network.
4. Implement the PyMuPDF, Ollama, and Chroma adapters with `-m integration` contract tests.
   > **Gate ✓** — `uv run pytest -m integration` green locally (Ollama running).
5. Wire `bootstrap.py` and the CLI `ingest` / `ask`.
   > **Gate ✓** — on a real arXiv PDF, `rag ask` streams an answer containing at least one `[p. N]`.

**Exit gate:**
- [x] Demo: ingest and ask on a real PDF works from the CLI.
- [x] Default `pytest` run green with fake adapters; `ruff` and `mypy --strict` clean.

#### M1.2 — Grounding (S2)

**Modules in scope:** `core.grounding`, `services.ask`
**Out:** UI, eval
**Surface for demo:** CLI shows `status:` plus the cited pages for in-scope and out-of-scope questions
**Vertical slice proven:** the system refuses without context and flags unverifiable answers

**Steps:**

1. Write failing tests for `passes_gate`, `build_prompt` (snapshot), and `validate_citations` (all branches); then implement.
   > **Gate ✓** — `uv run pytest tests/core/test_grounding.py` green, covering `ANSWERED` / `NOT_FOUND` / `UNVERIFIED` and the citation formats `[p. N]`, `[p. N, M]`, `[pp. N–M]`.
2. Integrate into `AskService`; add a test where the fake LLM call count is 0 on gate failure.
   > **Gate ✓** — `uv run pytest tests/services/test_ask.py -k gate` green.
3. Run the Ollama smoke test.
   > **Gate ✓** — `uv run pytest -m ollama` green: one real in-scope question → `ANSWERED`, one out-of-scope → `NOT_FOUND`.

**Exit gate:**
- [x] All three statuses demonstrable from the CLI.
- [x] PRD OQ-3 answered (is `qwen3:4b-instruct` citation-reliable?).

#### M1.3 — Hardening (S3)

**Modules in scope:** `services.ingest`, `services.health`, `adapters.pdf_pymupdf`, `adapters.store_chroma`, CLI `list` / `delete`
**Out:** UI, eval
**Surface for demo:** CLI error messages for a duplicate, scanned, oversized, or encrypted PDF and for Ollama being down
**Vertical slice proven:** every failure path ends in a clear message and consistent data

**Steps:**

1. SHA-256 `doc_id` plus dedupe (tests first).
   > **Gate ✓** — a test shows that re-ingesting a renamed copy writes 0 chunks.
2. Limits and typed errors with fixture PDFs (scanned, encrypted, oversized via config override).
   > **Gate ✓** — `uv run pytest tests/adapters -m integration -k pdf` green; each error message matches the PRD US-008 text.
3. All-or-nothing ingest test (the fake embedder fails on call N).
   > **Gate ✓** — the test asserts the store holds 0 chunks for that `doc_id`.
4. Health check plus the CLI `list` / `delete`.
   > **Gate ✓** — with Ollama stopped, `rag ask "x"` exits 1 with "Ollama is not running — start it with `ollama serve`"; `rag delete <id>` then `rag list` no longer shows the Document.

**Exit gate:**
- [x] Every row of the PRD US-007 … US-011 acceptance criteria has a passing test.

#### M1.4 — Streamlit (S4)

**Modules in scope:** `entrypoints.streamlit_app`, `bootstrap` (fake mode), E2E harness
**Out:** eval, CI
**Surface for demo:** browser at http://127.0.0.1:8501
**Vertical slice proven:** the full user flow in the browser, matching the reference sketch

**Steps:**

1. Set up the E2E harness: a pytest fixture launches Streamlit with `RAG_ADAPTERS=fake` on a free port; fixture PDFs (text, scanned).
   > **Gate ✓** — `uv run pytest tests/e2e --collect-only` lists 3 tests.
2. Write E2E-1 (failing), then build upload, selector, streaming answer, badge, and chunks panel.
   > **Gate ✓** — `uv run pytest tests/e2e/test_upload_ask.py` exits 0.
3. Write E2E-2 and E2E-3 (failing), then build the not-found and error states.
   > **Gate ✓** — `uv run pytest tests/e2e/test_not_found.py tests/e2e/test_scanned_pdf.py` exits 0.
4. Run a real-model demo.
   > **Gate ✓** — with real adapters, ask a question about an ingested arXiv paper; the answer has a green `ANSWERED` badge and correct page refs (screenshot saved to `docs/screenshots/m1.4.png`).

**Exit gate:**
- [x] `uv run pytest tests/e2e` passes (E2E-1, E2E-2, E2E-3).
- [x] Streamlit binds to `127.0.0.1` only (`.streamlit/config.toml` `server.address`).

#### M1.5 — Eval and observability (S5)

**Modules in scope:** `core.eval`, `services.eval`, CLI `eval`, OTel and `structlog` setup, GitHub Actions
**Out:** Phase 2 experiments
**Surface for demo:** a `rag eval` table plus a trace waterfall in Jaeger
**Vertical slice proven:** quality is measured and every ask is traceable

**Steps:**

1. Write failing tests for the metric functions, then implement them.
   > **Gate ✓** — `uv run pytest tests/core/test_eval.py` green against hand-computed fixtures.
2. Write `eval/golden.yaml` (2–3 arXiv papers, 20–30 questions, 5 out-of-scope) and `rag eval`.
   > **Gate ✓** — `uv run rag eval` prints the table and writes `eval/results/*.json`.
3. Calibrate `score_threshold` (try 0.40 / 0.45 / 0.50 / 0.55).
   > **Gate ✓** — ≥ 4 result files committed; the chosen threshold is recorded in D-08.
4. Add OTel spans and the `structlog` `request_id`.
   > **Gate ✓** — `uv run rag ask "x"` with the console exporter prints spans `ask`, `embed_query`, `vector_search`, `gate`, `llm_generate`, `validate_citations`. Logs contain no question text unless `RAG_DEBUG=1`.
5. Add the GitHub Actions CI.
   > **Gate ✓** — a push to a branch shows a green workflow run (ruff, mypy, unit, E2E in fake mode).

**Exit gate:**
- [x] hit@4 ≥ 80%, citation validity ≥ 90%, refusal ≥ 4/5 on the golden set.
- [x] CI green on `main`.

**Phase 1 exit gate:**
- [x] All M1.x exit gates checked.
- [x] `uv run pytest tests/e2e` passes for E2E-1 (upload → ask → cited answer), E2E-2 (out-of-scope → NOT_FOUND), and E2E-3 (scanned PDF → clear error).
- [x] `/security-review` run on the Phase 1 changes; no unresolved high-severity findings.
- [x] README "Getting started" verified on a clean clone.

**Anti-gate:** do not start Phase 2 if citation validity is < 80% or refusal is < 3/5. Fix the prompt, the threshold, or the model choice first. Phase 2 experiments need a trustworthy baseline.

**Rationale for this slicing:** vertical slices give a working, demo-able system after the first weekend (M1.1). Each later slice is then measured against something real. Building `core` fully before any adapter would leave chunking untested on real PDFs until late. The ordering follows risk:
- M1.1 proves the pipeline exists.
- M1.2 proves the core promise (grounding) before any UI polish.
- M1.3 closes the failure paths before a UI exposes them.
- M1.4 adds the UI on stable services.
- M1.5 measures, so threshold calibration happens against a complete system.

---

### Phase 2 — Retrieval experiments (open-ended, pick by interest)

**Goal:** improve quality measurably against the Phase 1 eval baseline.

**Scope:**
- Hybrid search (BM25 + vector), cross-encoder reranker, multi-turn query rewriting, `qwen3:8b` / other model comparison.
- Out of scope: new surfaces, deployment.

**Steps:**

1. For each experiment, add it behind config, then run `rag eval`.
   > **Gate ✓** — a result JSON committed per variant; README or `eval/NOTES.md` records whether the variant beats the baseline (yes/no per metric).

**Exit gate:**
- [x] At least 2 experiments compared against the baseline, with results committed. (Hybrid search: adopted, D-18. Chunk size 250: rejected. Reranker: dropped after the spike. See `eval/NOTES.md`.)
- [x] `/security-review` run on the changes; no unresolved high-severity findings. (2026-11-30: no findings.)

**Anti-gate:** do not merge an experiment as the default if it regresses any Phase 1 metric target.

### Phase 3 — Width expansion — Done, approved 2026-12-01

**Goal:** more inputs and surfaces.

**Scope:**
- `bge-m3` and Chinese PDFs, OCR for scanned PDFs, MCP server adapter.
- Out of scope: multi-user, cloud deployment.

**Steps:**

1. MCP adapter exposing `ingest`, `ask`, and `list`.
   > **Gate ✓** — Claude Code calls `ask` via MCP and receives an `Answer` with citations.
2. Chinese golden subset and `bge-m3` adapter.
   > **Gate ✓** — `rag eval` on the Chinese subset meets the Phase 1 targets.

**Exit gate:**
- [x] All existing E2E specs still pass; the new adapters have contract tests. (MCP server, `bge-m3` on the CPU as the default embedder (D-04), opt-in OCR (D-05). See `tasks/todo.md` M3.1–M3.3.)
- [x] `/security-review` run; no unresolved high-severity findings. (2026-12-01: no findings.)

### Phase 4 — Deployment / depth (re-plan with a new planning interview)

Docker image built locally and pushed to a private Docker Hub repo with an explicit version tag (CLAUDE.md §7), an optional VPS, an optional cloud `LLMPort` adapter. Gates are intentionally light; re-plan when Phase 3 closes.

---

## §5 Architecture Snapshot

Hexagonal modular monolith in one Python package: the Streamlit and CLI entrypoints call services, services call the pure core and ports, and adapters reach Ollama, Chroma, and PyMuPDF. Everything is local. Detail: [architecture.md](architecture.md).

| Phase gate | Architecture change |
|---|---|
| MVP (Phase 1) | Embedded Chroma, Ollama on localhost, no Docker, console/optional Jaeger tracing, fake adapters for tests |
| Phase 2 | Optional BM25 index (in-process, e.g. `rank-bm25`) alongside Chroma; reranker as a new port |
| Phase 3 | New entrypoint `mcp_server`; new embedder adapter; optional OCR loader adapter |
| Phase 4 | Container image; if remote, add auth and TLS at the boundary and move secrets to env files on the host. Requires a new security review |

---

## §6 KPI Summary

**North Star:** *citation validity on the golden set*, the share of answers whose cited pages are all genuinely among the retrieved chunks.

| Phase | Gating metric | Target |
|---|---|---|
| Phase 0 | Spike citation compliance / speed | ≥ 4/5 / ≥ 10 tok/s |
| Phase 1 | Retrieval hit@4 | ≥ 80% |
| Phase 1 | Citation validity (North Star) | ≥ 90% |
| Phase 1 | Refusal correctness | ≥ 4/5 |
| Phase 1 | Ask latency p50 (full answer) | < 20 s |
| Phase 1 | Partial Documents after a failed ingest | 0 |
| Phase 1 | E2E-1..3 + CI | 100% green |
| Phase 2 | Experiments with committed comparisons | ≥ 2 |
| Phase 2 | Regression on any Phase 1 target | 0 |
| All | Document content leaving the machine | 0 incidents |

**Anti-metric kill switch:** if after M1.5 calibration citation validity is < 80% or refusal is < 3/5, stop and re-evaluate the model choice (D-04) and prompt design before any Phase 2 work.

---

## §7 Risk Register

| # | Risk | L | I | Phase | Mitigation |
|---|---|---|---|---|---|
| R1 | `qwen3:4b-instruct` ignores the citation format / hallucinates | High | Med | 0–1 | Phase 0 spike; few-shot prompt; validation → `UNVERIFIED`; config switch to an 8B model |
| R2 | 4 GB VRAM exhausted; LLM and embedder swapping | Med | Med | 1 | Small embed model; `num_ctx` ≤ 8192; top-k=4; check `ollama ps` |
| R3 | `score_threshold` miscalibrated | High | Low | 1 | Config value; calibrated in M1.5 against the golden set |
| R4 | Prompt injection embedded in PDF text (architecture §10 accepted risk) | Med | Low (single user) | 1 | Context tags, data-not-instructions prompt, citation validation; revisit before any multi-user phase |
| R5 | Bandwidth: a weekend project stalls between slices | Med | Med | 1 | Vertical slices; each one demo-able on its own |
| R6 | Disk space (~140 GB free) | Low | Low | 1 | Models ~3 GB; Chroma tiny; monitor before Phase 2 model experiments |
| R7 | PyMuPDF AGPL licence | Low | Med (only if distributed) | 4 | Personal use is fine; swap to pypdf or get a licence before any distribution |
| R8 | Hostile PDF exploits the parser (architecture §10 accepted risk) | Low | Med | 1 | Ingest only self-chosen PDFs; keep `pymupdf` updated |
| R9 | No encryption at rest for `data/chroma` (architecture §10 accepted risk) | Low | Low | 1 | Rely on BitLocker; content is rebuildable; revisit in Phase 4 if remote |
| R10 | Employer-confidential documents ingested and later sent to a cloud adapter | Low | High | 4 | v1 is local-only; any cloud `LLMPort` adapter must ship with an explicit opt-in and a warning |
| R11 | Fakes drift from real adapters → green E2E on a broken app | Med | Med | 1 | Shared adapter contract tests (`-m integration`); Ollama smoke at each slice exit |

Not applicable to this project: supply-side adoption, unattended supply side, CASL, distribution host policy, supply churn, unit economics, bilingual UI, third-party cost spikes, data residency at open beta, single VPS SPOF.

---

## §8 Compliance Notes

- **PIPEDA:** not applicable in v1. There is a single local user, no collection of others' personal information, and no data leaves the device. If personal documents are ingested, they stay on the user's own machine.
- **CASL:** not applicable (no messaging).
- **Licences:** PyMuPDF is AGPL-3.0. It is fine for personal use; review before distribution (R7). Model licences: Qwen3 (Apache 2.0), nomic-embed-text (Apache 2.0). Confirm at pull time.
- **Employer policy:** do not ingest employer-confidential material into this project unless policy allows local processing on a personal device.

---

## §9 Open Questions

| # | Question | Owner | Deadline | Status |
|---|----------|-------|----------|--------|
| 1 | Golden-set papers (2–3 arXiv) | Maintainer | Before M1.5 | Resolved: Attention Is All You Need (1706.03762) and RAG (2005.11401), `eval/golden.yaml` |
| 2 | Final `score_threshold` | Claude | End of M1.5 | Resolved: 0.55 (D-08) |
| 3 | Is `qwen3:4b-instruct` citation-reliable, or is an 8B model needed? | Claude | Phase 0 exit | Open |
| 4 | Token counter: real tokenizer vs chars/4 approximation | Claude | M1.1 step 2 | Open |

---

## §10 Out of Scope (MVP)

- Multi-user, authentication, sharing, remote access.
- Scanned PDFs / OCR; non-English documents; non-PDF formats.
- Multi-turn conversation memory / query rewriting.
- Hybrid search, BM25, rerankers.
- Cloud LLM or embedding APIs.
- MCP server or REST API adapter.
- Docker images, VPS deployment, backups.
- LLM-as-judge evaluation, Prometheus metrics, alerting.
- Retaining uploaded PDF files after ingest.

---

## §11 Related Artifacts

- [architecture.md](architecture.md)
- [prd.md](prd.md)
- [use-cases.md](use-cases.md)
- [deliverables.md](deliverables.md)
- [../tasks/todo.md](../tasks/todo.md)
