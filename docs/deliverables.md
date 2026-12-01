# Deliverables — my-first-rag

```
Owner: Maintainer
Created: 2026-11-28
Status: Draft

Companion docs: docs/plan.md · docs/prd.md · docs/architecture.md · docs/use-cases.md
```

This document is the single reference for what is deliverable and verifiable at the end of each project phase, and how to try each deliverable from a cold start.

> The E2E gates use **`pytest-playwright` (Python)**, not `npx playwright` (D-14). The equivalent gate is `uv run pytest tests/e2e/<spec>.py` exiting 0.

---

## §1 Overview

| DL-ID | Phase | Milestone | Type | Deliverable | Status |
|---|---|---|---|---|---|
| DL-0.1 | Phase 0 — Pre-build spike | — | doc | Planning doc set (README, PRD, architecture, plan, use-cases, deliverables, tasks) | Done |
| DL-0.2 | Phase 0 — Pre-build spike | — | integration | Ollama running `qwen3:4b-instruct` + `nomic-embed-text` on GPU | Planned |
| DL-0.3 | Phase 0 — Pre-build spike | — | doc | `docs/spike-notes.md`: tokens/s, citation compliance, score range | Planned |
| DL-1.1 | Phase 1 — MVP | M1.1 | infra | Project scaffold and quality gates (`uv`, `ruff`, `mypy`, `pytest`, import contract) | Planned |
| DL-1.2 | Phase 1 — MVP | M1.1 | test | Page-aware chunker with unit tests | Planned |
| DL-1.3 | Phase 1 — MVP | M1.1 | ui | `rag ingest` CLI | Planned |
| DL-1.4 | Phase 1 — MVP | M1.1 | ui | `rag ask` CLI with streamed, cited answer | Planned |
| DL-1.5 | Phase 1 — MVP | M1.2 | feature | Three-layer grounding (gate, prompt, citation validation) | Planned |
| DL-1.6 | Phase 1 — MVP | M1.2 | test | Real-model smoke test (`-m ollama`) | Planned |
| DL-1.7 | Phase 1 — MVP | M1.3 | feature | Dedupe, limits, typed errors, all-or-nothing ingest | Planned |
| DL-1.8 | Phase 1 — MVP | M1.3 | feature | Ollama health check | Planned |
| DL-1.9 | Phase 1 — MVP | M1.3 | ui | `rag list` / `rag delete` | Planned |
| DL-1.10 | Phase 1 — MVP | M1.4 | ui | Streamlit app at `127.0.0.1:8501` | Planned |
| DL-1.11 | Phase 1 — MVP | M1.4 | test | Playwright E2E suite (E2E-1, E2E-2, E2E-3) in fake mode | Planned |
| DL-1.12 | Phase 1 — MVP | M1.5 | feature | Golden set and `rag eval` | Planned |
| DL-1.13 | Phase 1 — MVP | M1.5 | infra | Structured logs and OTel tracing | Planned |
| DL-1.14 | Phase 1 — MVP | M1.5 | infra | GitHub Actions CI | Planned |
| DL-2.1 | Phase 2 — Retrieval experiments | — | feature | Hybrid search (BM25 + vector) with eval comparison | Deferred |
| DL-2.2 | Phase 2 — Retrieval experiments | — | feature | Reranker with eval comparison | Deferred |
| DL-2.3 | Phase 2 — Retrieval experiments | — | feature | Multi-turn query rewriting | Deferred |
| DL-3.1 | Phase 3 — Width expansion | — | api | MCP server (`ingest`, `ask`, `list`) | Deferred |
| DL-3.2 | Phase 3 — Width expansion | — | feature | Chinese PDFs via `bge-m3` | Deferred |
| DL-3.3 | Phase 3 — Width expansion | — | feature | OCR for scanned PDFs | Deferred |

---

## §2 Phase 0 — Pre-build spike

**Goal:** prove that the laptop can run the chosen local models with acceptable citation behaviour before writing project code.

**Prerequisites:**
```
Checklist:
- [ ] Windows laptop with NVIDIA driver installed (GTX 1650 Ti)
- [ ] Ollama installed from https://ollama.com/download
- [ ] Python 3.12 + uv installed (`uv --version`)
```

##### DL-0.1 — Planning doc set

| Field | Value |
|---|---|
| **Type** | doc |
| **Phase** | Phase 0 — Pre-build spike |
| **Milestone** | N/A |
| **Traces to** | Planning-interview decisions D-01 … D-17 |
| **Demo surface** | Files in the repo |

**What it is:** the agreed design, before any code is written.

**How to try it:**
1. `ls README.md docs/ tasks/`
2. Open `docs/plan.md` §3 and confirm that D-01 … D-17 are listed.

**Verification checklist:**
- [ ] `README.md`, `docs/{prd,architecture,plan,use-cases,deliverables}.md`, and `tasks/todo.md` exist.
- [ ] Mermaid diagrams render in VS Code preview / GitHub.

**Known limitations at this phase:** `docs/spike-notes.md` is pending (DL-0.3).

##### DL-0.2 — Ollama with models on GPU

| Field | Value |
|---|---|
| **Type** | integration |
| **Phase** | Phase 0 — Pre-build spike |
| **Milestone** | N/A |
| **Traces to** | D-03, D-04; plan Phase 0 step 1 |
| **Demo surface** | Terminal |

**What it is:** the local model runtime that every later deliverable depends on.

**How to try it:**
1. `ollama pull qwen3:4b-instruct && ollama pull nomic-embed-text`
2. `ollama list`: both models are listed.
3. `ollama run qwen3:4b-instruct "Say hi"`, then in a second terminal run `ollama ps`.

**Verification checklist:**
- [ ] `ollama ps` shows `qwen3:4b-instruct` mostly on GPU in the PROCESSOR column (a split such as `34%/66% CPU/GPU` is fine if eval rate is at least 10 tok/s).
- [ ] `curl http://127.0.0.1:11434/api/tags` returns JSON listing both models.

**Known limitations at this phase:** no project code uses it yet (see DL-1.3).

##### DL-0.3 — Spike notes

| Field | Value |
|---|---|
| **Type** | doc |
| **Phase** | Phase 0 — Pre-build spike |
| **Milestone** | N/A |
| **Traces to** | plan Phase 0 steps 2–3; PRD OQ-3; plan OQ-3 |
| **Demo surface** | `docs/spike-notes.md` |

**What it is:** evidence that `qwen3:4b-instruct` follows the `[p. N]` format and runs at a usable speed, plus the observed cosine score range that seeds the D-08 threshold.

**How to try it:**
1. Run the throwaway prompt script (in the scratchpad, not committed) 5 times against `qwen3:4b-instruct`, with 4 `<context page="N">` passages.
2. Run `ollama run qwen3:4b-instruct --verbose "..."` and read `eval rate` (tokens/s).
3. Record the results in `docs/spike-notes.md`.

**Verification checklist:**
- [ ] The file records: citation compliance (x/5), tokens/s, related versus unrelated cosine scores.
- [ ] The file records a decision: keep `qwen3:4b-instruct` or switch.
- [ ] Compliance ≥ 4/5 and speed ≥ 10 tok/s; otherwise plan's anti-gate applies.

**Known limitations at this phase:** a manual measurement, not automated (the automated version is DL-1.12).

**Phase exit gate summary** (see [plan.md §4 Phase 0](plan.md)):
- [ ] All DL-0.x deliverables verified.
- [ ] Spike results (tokens/s, citation compliance, score range) noted in `docs/spike-notes.md`.
- [ ] Decision recorded: stay on `qwen3:4b-instruct`, or switch the default to `qwen3:8b` / another model.

---

## §3 Phase 1 — MVP

**Goal:** the User can ingest PDFs and ask grounded, cited questions from both the CLI and the browser, with quality measured by `rag eval`.

**Prerequisites:**
```
Checklist:
- [ ] Phase 0 exit gate passed (DL-0.2, DL-0.3)
- [ ] `ollama serve` running (or the Ollama Windows service started)
- [ ] `uv sync` completed in the repo root
- [ ] Optional: `cp .env.example .env.local` and adjust `RAG_CHUNK_SIZE`, `RAG_SCORE_THRESHOLD`, `RAG_LLM_MODEL`, `RAG_EMBED_MODEL`
- [ ] A public test PDF, e.g. download an arXiv paper to `samples/paper.pdf` (gitignored)
- [ ] For E2E: `uv run playwright install chromium`
```

##### DL-1.1 — Project scaffold and quality gates

| Field | Value |
|---|---|
| **Type** | infra |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.1 |
| **Traces to** | D-09, D-10; plan M1.1 step 1 |
| **Demo surface** | Terminal |

**What it is:** the `src/rag/` hexagonal layout with lint, type, test, and boundary checks wired up from the start.

**How to try it:**
1. `uv run ruff check .` prints `All checks passed!`
2. `uv run mypy .` prints `Success: no issues found in N source files`
3. `uv run lint-imports` shows the contract `rag.core is independent` as `KEPT`.
4. `uv run pytest` exits 0.

**Verification checklist:**
- [ ] `src/rag/{core,services,adapters,entrypoints}/`, `config.py`, and `bootstrap.py` exist.
- [ ] `.gitignore` contains `data/`, `.env.local`, `samples/`.
- [ ] Adding `import chromadb` to any file under `src/rag/core/` makes `ruff` (TID251) and `lint-imports` fail.

**Known limitations at this phase:** no CI yet (DL-1.14).

##### DL-1.2 — Page-aware chunker

| Field | Value |
|---|---|
| **Type** | test |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.1 |
| **Traces to** | US-002, FR-2, D-06 |
| **Demo surface** | Automated test |

**What it is:** a pure function that slices pages into ~400-token chunks without ever crossing a page boundary. This is what makes citations exact.

**How to try it:**
1. `uv run pytest tests/core/test_chunking.py -v`
2. Observe the passing tests, including `test_no_chunk_spans_two_pages`, `test_overlap_respected`, `test_trailing_fragment_merged`, and `test_empty_page_yields_no_chunks`.

**Verification checklist:**
- [ ] All chunking tests pass.
- [ ] `src/rag/core/chunking.py` imports only the stdlib and `rag.core.models`.

**Known limitations at this phase:** the token count uses an approximation until PRD OQ-4 is resolved.

##### DL-1.3 — `rag ingest` CLI

| Field | Value |
|---|---|
| **Type** | ui |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.1 |
| **Traces to** | US-001, FR-1, FR-3, FR-4; UC-02 |
| **Demo surface** | CLI |

**What it is:** a command that turns a PDF into stored, searchable chunks.

**How to try it:**
1. `uv run rag ingest samples/paper.pdf`
2. Watch the progress bar finish.
3. Expected final line: `Indexed paper.pdf: 14 pages, 52 chunks (doc_id=3f9a1c0b7e2d)`
4. `ls data/chroma` shows that Chroma files exist.

**Verification checklist:**
- [ ] The command exits 0 with the line above.
- [ ] `uv run pytest tests/services/test_ingest.py` passes without Ollama.

**Known limitations at this phase:** no dedupe or limits yet (DL-1.7).

##### DL-1.4 — `rag ask` CLI

| Field | Value |
|---|---|
| **Type** | ui |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.1 |
| **Traces to** | US-003, FR-8, FR-11; UC-04 |
| **Demo surface** | CLI |

**What it is:** ask a question and see a streamed answer with page references and the chunks that were used.

**How to try it:**
1. `uv run rag ask "What is the main contribution of this paper?"`
2. Watch the tokens stream.
3. Expected tail:
   ```
   The paper proposes ... [p. 2]
   ─ citations: p.2  ·  chunks: paper.pdf p.2 (0.71), p.1 (0.64), p.9 (0.58), p.3 (0.55)
   ```
4. `uv run rag ask "..." --doc 3f9a1c0b7e2d` restricts retrieval to one Document.

**Verification checklist:**
- [ ] The answer contains at least one `[p. N]`.
- [ ] The listed chunks show filename, page, and score.

**Known limitations at this phase:** no gate or validation yet, so an out-of-scope question still gets an answer (fixed in DL-1.5).

##### DL-1.5 — Three-layer grounding

| Field | Value |
|---|---|
| **Type** | feature |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.2 |
| **Traces to** | US-004, US-005, US-006; FR-9, FR-10, FR-12; D-08; UC-04 |
| **Demo surface** | CLI + automated tests |

**What it is:** the system refuses when nothing relevant is retrieved, and it labels each answer `ANSWERED`, `NOT_FOUND`, or `UNVERIFIED`.

**How to try it:**
1. In-scope: `uv run rag ask "What datasets are used?"` ends with `status: ANSWERED · citations: p.7`
2. Out-of-scope: `uv run rag ask "What is the capital of Peru?"` prints `No relevant content found in your documents` with `status: NOT_FOUND`, and no tokens stream (the LLM was not called).
3. `uv run pytest tests/core/test_grounding.py tests/services/test_ask.py -v`

**Verification checklist:**
- [ ] The out-of-scope question returns NOT_FOUND in under 2 s, which shows that no generation happened.
- [ ] Tests pass for all three statuses and for the citation formats `[p. 3]`, `[p. 3, 5]`, `[pp. 3–5]`.
- [ ] `test_gate_failure_makes_zero_llm_calls` passes.

**Known limitations at this phase:** `score_threshold` = 0.5 is uncalibrated (calibrated in DL-1.12).

##### DL-1.6 — Real-model smoke test

| Field | Value |
|---|---|
| **Type** | test |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.2 |
| **Traces to** | plan M1.2 step 3; R1, R11 |
| **Demo surface** | Automated test (manual trigger) |

**What it is:** proves that the real `qwen3:4b-instruct` and `nomic-embed-text` work end to end, not just the fakes.

**How to try it:**
1. Make sure Ollama is running.
2. `uv run pytest -m ollama -v`

**Verification checklist:**
- [ ] `test_real_in_scope_answered` passes.
- [ ] `test_real_out_of_scope_not_found` passes.

**Known limitations at this phase:** not run in CI (no GPU there).

##### DL-1.7 — Dedupe, limits, typed errors, atomic ingest

| Field | Value |
|---|---|
| **Type** | feature |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.3 |
| **Traces to** | US-007, US-008, US-009; FR-5, FR-6, FR-7; D-11; UC-02 |
| **Demo surface** | CLI |

**What it is:** every ingest failure ends with a clear message and consistent data.

**How to try it:**
1. Duplicate: `cp samples/paper.pdf samples/copy.pdf && uv run rag ingest samples/copy.pdf` prints `already indexed (doc_id=3f9a1c0b7e2d), nothing written`.
2. Scanned: `uv run rag ingest tests/fixtures/scanned.pdf` prints `This PDF appears to be scanned. Set RAG_OCR=on to read it with OCR.` and exits 1 (with `RAG_OCR=on` it is indexed instead).
3. Encrypted: `uv run rag ingest tests/fixtures/encrypted.pdf` prints `Cannot read this PDF (encrypted or corrupt).` and exits 1.
4. Too large: `RAG_MAX_PAGES=5 uv run rag ingest samples/paper.pdf` prints `PDF exceeds the 5-page limit.` and exits 1.
5. `uv run pytest tests/services/test_ingest.py -k "atomic or duplicate" -v`

**Verification checklist:**
- [ ] After steps 2–4, `uv run rag list` shows no new Documents.
- [ ] `test_embed_failure_writes_nothing` passes.

**Known limitations at this phase:** none.

##### DL-1.8 — Ollama health check

| Field | Value |
|---|---|
| **Type** | feature |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.3 |
| **Traces to** | US-010, FR-15; UC-01 |
| **Demo surface** | CLI |

**What it is:** a fast, actionable failure when Ollama or a model is missing.

**How to try it:**
1. Stop Ollama (quit it from the tray, or `taskkill /IM ollama.exe /F`).
2. `uv run rag ask "x"` prints `Ollama is not running — start it with \`ollama serve\`.` and exits 1 within about 2 s.
3. Start Ollama and set `RAG_EMBED_MODEL=missing-model`, then `uv run rag ask "x"` prints `Model \`missing-model\` not found — run \`ollama pull missing-model\`.`

**Verification checklist:**
- [ ] Both messages match exactly.
- [ ] `uv run pytest tests/services/test_health.py` passes.

**Known limitations at this phase:** none.

##### DL-1.9 — `rag list` / `rag delete`

| Field | Value |
|---|---|
| **Type** | ui |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.3 |
| **Traces to** | US-011, FR-14; UC-06 |
| **Demo surface** | CLI |

**What it is:** see and remove indexed Documents.

**How to try it:**
1. `uv run rag list`:
   ```
   doc_id        filename    pages  chunks
   3f9a1c0b7e2d  paper.pdf   14     52
   ```
2. `uv run rag delete 3f9a1c0b7e2d` prints `Deleted paper.pdf`.
3. `uv run rag list` no longer shows it.
4. `uv run rag delete ffffffffffff` prints `Document not found` and exits 1.

**Verification checklist:**
- [ ] All four outputs are observed.
- [ ] After the delete, `rag ask` about that paper returns NOT_FOUND.

**Known limitations at this phase:** no delete from the UI.

##### DL-1.10 — Streamlit app

| Field | Value |
|---|---|
| **Type** | ui |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.4 |
| **Traces to** | US-012, US-013; FR-19; UC-03, UC-05 |
| **Demo surface** | Browser at http://127.0.0.1:8501 |

**What it is:** the "Chat with Your PDFs" page: upload, pick a document, ask, see the streamed answer, the badge, and the chunks.

**How to try it:**
1. `uv run streamlit run src/rag/entrypoints/streamlit_app.py`
2. Open http://127.0.0.1:8501.
3. Sidebar → **Upload PDF(s)** → choose `samples/paper.pdf`. The progress bar reaches 100% and `paper.pdf` appears in the list.
4. Document selector → `paper.pdf`. Type `What is the main contribution?` and click **Ask**.
5. The text streams in, then a green **ANSWERED** badge, `Citations: p. 2`, and an expander **Retrieved chunks (4)** showing page and score.
6. Ask `What is the capital of Peru?` and see a grey **NOT_FOUND** badge with "No relevant content found in your documents".
7. Run the automated gate: `uv run pytest tests/e2e -v` shows `3 passed`.

**Verification checklist:**
- [ ] `uv run pytest tests/e2e/test_upload_ask.py` exits 0 (happy path: upload → ask → ANSWERED with `[p. N]`).
- [ ] `uv run pytest tests/e2e/test_not_found.py` exits 0 (gate path).
- [ ] `uv run pytest tests/e2e/test_scanned_pdf.py` exits 0 (error path, and the app stays usable).
- [ ] `netstat -ano | findstr 8501` shows only `127.0.0.1:8501`, not `0.0.0.0`.

**Known limitations at this phase:** single-turn only (DL-2.3); no Playwright spec for UNVERIFIED or Duplicate yet (test backlog).

##### DL-1.11 — Playwright E2E suite

| Field | Value |
|---|---|
| **Type** | test |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.4 |
| **Traces to** | US-014, D-14; plan Phase 1 exit gate |
| **Demo surface** | Automated test |

**What it is:** browser tests that run the real Streamlit app against fake adapters, so they need no Ollama and give deterministic results.

**How to try it:**
1. `uv run playwright install chromium` (once).
2. `uv run pytest tests/e2e -v`
3. Expected:
   ```
   tests/e2e/test_upload_ask.py::test_upload_then_ask_shows_cited_answer PASSED
   tests/e2e/test_not_found.py::test_out_of_scope_shows_not_found PASSED
   tests/e2e/test_scanned_pdf.py::test_scanned_pdf_shows_error_and_app_recovers PASSED
   ```
4. Headed debugging: `uv run pytest tests/e2e --headed --slowmo 300`

**Verification checklist:**
- [ ] 3 passed, 0 failed.
- [ ] The fixture starts Streamlit with `RAG_ADAPTERS=fake` and stops it after the session.

**Known limitations at this phase:** fakes may drift from the real adapters. This is mitigated by the `-m integration` contract tests and DL-1.6.

##### DL-1.12 — Golden set and `rag eval`

| Field | Value |
|---|---|
| **Type** | feature |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.5 |
| **Traces to** | US-015, FR-17, D-13; UC-07 |
| **Demo surface** | CLI + `eval/results/` |

**What it is:** a repeatable measurement of retrieval and grounding quality.

**How to try it:**
1. `uv run rag eval`
2. Expected table:
   ```
   metric               value   target
   hit@4                0.86    ≥0.80  ✓
   citation_validity    0.92    ≥0.90  ✓
   refusal_correctness  5/5     ≥4/5   ✓
   latency_p50_s        14.2    <20    ✓
   saved: eval/results/2026-12-12T10-30-00-a1b2c3.json
   ```
3. Compare a variant: `uv run rag eval --set chunk_size=300 --set score_threshold=0.45`
4. `ls eval/results/` shows a new JSON file per run.

**Verification checklist:**
- [ ] `eval/golden.yaml` has 20–30 items, including 5 with `out_of_scope: true`.
- [ ] ≥ 4 result files exist from the threshold calibration; the chosen value is recorded in plan D-08.
- [ ] `uv run pytest tests/core/test_eval.py` passes.

**Known limitations at this phase:** English golden set only.

##### DL-1.13 — Structured logs and tracing

| Field | Value |
|---|---|
| **Type** | infra |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.5 |
| **Traces to** | US-016, FR-18, D-16; UC-08 |
| **Demo surface** | Terminal + Jaeger UI |

**What it is:** a JSON log line and per-stage spans for every ask and ingest, so slow stages are visible.

**How to try it:**
1. `uv run rag ask "What datasets are used?"`. Stderr shows JSON logs such as `{"event":"ask_completed","request_id":"…","status":"ANSWERED","top_score":0.71,"latency_ms":13870}`, plus console spans.
2. `docker run -d --name jaeger -p 16686:16686 -p 4317:4317 jaegertracing/all-in-one`
3. `set OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4317` (cmd) or `$env:OTEL_EXPORTER_OTLP_ENDPOINT="http://127.0.0.1:4317"` (PowerShell), then run `rag ask` again.
4. Open http://127.0.0.1:16686, select service `rag`, and open the trace.

**Verification checklist:**
- [ ] The trace shows the child spans `embed_query`, `vector_search`, `gate`, `llm_generate`, `validate_citations`.
- [ ] The logs do not contain the question text. With `RAG_DEBUG=1` they do.

**Known limitations at this phase:** no metrics or alerting.

##### DL-1.14 — GitHub Actions CI

| Field | Value |
|---|---|
| **Type** | infra |
| **Phase** | Phase 1 — MVP |
| **Milestone** | M1.5 |
| **Traces to** | US-017, FR-20; UC-09 |
| **Demo surface** | GitHub Actions tab |

**What it is:** every push automatically runs lint, types, the import contract, unit tests, and E2E in fake mode.

**How to try it:**
1. `git push` a branch.
2. Run `gh run watch`, or open https://github.com/hohowin/my-first-rag/actions.
3. Expected: the workflow `ci` shows green steps: `ruff`, `mypy`, `lint-imports`, `pytest (unit)`, `pytest (e2e)`.

**Verification checklist:**
- [ ] `gh run list --limit 1` shows `completed  success`.
- [ ] Deliberately breaking a type causes the `mypy` step to fail.

**Known limitations at this phase:** no Ollama in CI. Real-model coverage is manual (DL-1.6).

**Phase exit gate summary** (see [plan.md §4 Phase 1](plan.md)):
- [ ] All DL-1.x deliverables verified.
- [ ] All M1.x exit gates checked.
- [ ] `uv run pytest tests/e2e` passes for E2E-1 (upload → ask → cited answer), E2E-2 (out-of-scope → NOT_FOUND), and E2E-3 (scanned PDF → clear error).
- [ ] `/security-review` run on the Phase 1 changes; no unresolved high-severity findings.
- [ ] README "Getting started" verified on a clean clone.

---

## §4 Phase 2 — Retrieval experiments

**Phase 2+ — not in current scope.**

**Goal:** measurably improve quality against the Phase 1 eval baseline.

**Prerequisites:**
```
Checklist:
- [ ] Phase 1 exit gate passed
- [ ] Baseline eval result committed (DL-1.12)
```

##### DL-2.1 — Hybrid search

| Field | Value |
|---|---|
| **Type** | feature |
| **Phase** | Phase 2 — Retrieval experiments |
| **Milestone** | N/A |
| **Traces to** | FR-21 |
| **Demo surface** | CLI |

**What it is:** BM25 + vector fusion behind config.

**How to try it:**
1. `uv run rag eval --set retrieval=hybrid`
2. Compare the result with the baseline JSON.

**Verification checklist:**
- [ ] The result JSON is committed.
- [ ] `eval/NOTES.md` records whether it beats the baseline (yes/no per metric).

**Known limitations at this phase:** > TBD — requires input: which fusion method (RRF vs weighted).

##### DL-2.2 — Reranker

| Field | Value |
|---|---|
| **Type** | feature |
| **Phase** | Phase 2 — Retrieval experiments |
| **Milestone** | N/A |
| **Traces to** | FR-21 |
| **Demo surface** | CLI |

**What it is:** re-orders the top-20 candidates down to the top-4.

**How to try it:**
1. `uv run rag eval --set reranker=on`
2. Compare the result with the baseline JSON.

**Verification checklist:**
- [ ] Result committed; VRAM fits (`ollama ps` + reranker < 4 GB).

**Known limitations at this phase:** > TBD — requires input: reranker model choice given 4 GB VRAM.

##### DL-2.3 — Multi-turn

| Field | Value |
|---|---|
| **Type** | feature |
| **Phase** | Phase 2 — Retrieval experiments |
| **Milestone** | N/A |
| **Traces to** | FR-22 |
| **Demo surface** | Browser |

**What it is:** follow-up questions are rewritten into standalone queries.

**How to try it:**
1. In Streamlit, ask "What benchmarks are used?" then "Which one is hardest?"
2. Confirm that the second answer cites the correct page.

**Verification checklist:**
- [ ] A new E2E spec `tests/e2e/test_followup.py` exits 0.

**Known limitations at this phase:** doubles the LLM calls per question.

---

## §5 Phase 3 — Width expansion

**Phase 3+ — not in current scope.**

##### DL-3.1 — MCP server

| Field | Value |
|---|---|
| **Type** | api |
| **Phase** | Phase 3 — Width expansion |
| **Milestone** | N/A |
| **Traces to** | FR-24; UC-10 |
| **Demo surface** | Claude Code |

**What it is:** exposes `ingest`, `ask`, and `list` as MCP tools over stdio.

**How to try it:**
1. `claude mcp add rag -- uv run rag-mcp`
2. In Claude Code, ask "What does my paper say about benchmarks?"

**Verification checklist:**
- [ ] The tool call returns an answer with page citations.

**Known limitations at this phase:** local only.

##### DL-3.2 — Chinese PDFs

| Field | Value |
|---|---|
| **Type** | feature |
| **Phase** | Phase 3 — Width expansion |
| **Milestone** | N/A |
| **Traces to** | FR-23 |
| **Demo surface** | CLI |

**What it is:** a `bge-m3` embedder adapter and a Chinese golden subset.

**How to try it:**
1. `RAG_EMBED_MODEL=bge-m3 uv run rag eval --golden eval/golden-zh.yaml`

**Verification checklist:**
- [ ] The Phase 1 metric targets are met on the Chinese subset.

**Known limitations at this phase:** VRAM contention with the LLM.

##### DL-3.3 — OCR

| Field | Value |
|---|---|
| **Type** | feature |
| **Phase** | Phase 3 — Width expansion |
| **Milestone** | N/A |
| **Traces to** | FR-25 |
| **Demo surface** | CLI |

**What it is:** scanned PDFs become ingestible.

**How to try it:**
1. `uv run rag ingest tests/fixtures/scanned.pdf` now indexes the file instead of raising `ScannedPdfError`.

**Verification checklist:**
- [ ] E2E-3 is updated to reflect the new behaviour and passes.

**Known limitations at this phase:** > TBD — requires input: OCR engine (Tesseract vs a PyMuPDF OCR plugin).

---

## §6 How to Run a Full End-to-End Demo (Phase 1)

**1. Start the stack**
```bash
ollama serve                         # skip if the Ollama service is already running
uv sync
uv run streamlit run src/rag/entrypoints/streamlit_app.py
# optional tracing
docker run -d --name jaeger -p 16686:16686 -p 4317:4317 jaegertracing/all-in-one
```

**2. Walk through the primary flow**
- Show that the environment is healthy: `rag list` responds (DL-1.8).
- Ingest from the CLI (DL-1.3), then re-ingest a copy to show dedupe (DL-1.7).
- Try a scanned PDF to show the clear rejection (DL-1.7).
- Switch to the browser (DL-1.10): upload a second paper, ask an in-scope question, and point out the streamed answer, the green **ANSWERED** badge, `[p. N]`, and the retrieved chunks panel.
- Ask an out-of-scope question to show **NOT_FOUND**, returned instantly because the LLM was skipped (DL-1.5).
- Run `rag eval` to show the metric table against the targets (DL-1.12).
- Open Jaeger and show the span waterfall for the last ask (DL-1.13).
- Show the green CI run and `uv run pytest tests/e2e` passing (DL-1.11, DL-1.14).

**3. Show the key outputs**
- http://127.0.0.1:8501: the answer with the badge and citations.
- Terminal: the `rag eval` table meeting all four targets.
- http://127.0.0.1:16686: the trace showing that `llm_generate` dominates latency.
- GitHub Actions: the latest `ci` run in green.

**4. Tear down**
```bash
# Ctrl+C the Streamlit process
docker rm -f jaeger
# optional: wipe the local index (rebuildable from PDFs)
rm -rf data/chroma
```
