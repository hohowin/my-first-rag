# PROJECT.md

> Architecture, conventions, and commands. Referenced by `CLAUDE.md` §0, §4, §5. Design detail lives in [docs/architecture.md](docs/architecture.md).

## Stack

- Language: Python 3.12, managed with `uv` (`pyproject.toml` + `uv.lock`)
- Runtime: Ollama (`qwen3:4b-instruct`, `bge-m3`), Chroma, PyMuPDF, pydantic-settings, Typer, Streamlit, structlog, OpenTelemetry
- Lint: `ruff` · Types: `mypy --strict` · Tests: `pytest` · Boundaries: `import-linter`
- Diagrams: Mermaid

## Layers

- `src/rag/core/` — pure logic. No I/O, no side effects (no `print()`, `input()`, `open()`, network, disk). Enforced by `src/rag/core/ruff.toml` (TID251 banned imports, T20) and the import-linter contracts in `pyproject.toml`.
- `src/rag/services/` — use-case orchestration over core ports. Imports core only.
- `src/rag/adapters/` — implement core ports (Ollama, Chroma, PyMuPDF, fakes).
- `src/rag/entrypoints/` — CLI (Typer), Streamlit, and the MCP server (stdio). Call services via `bootstrap.py`.
- Dependency rule: `entrypoints → bootstrap → services → core`, `adapters → core`.
- Tests mirror the structure of the code they cover.
- API handlers are sync (`def`, not `async def`) when they wrap blocking calls.

## Commands

Run from the repo root. If `uv` is not on PATH, use `python -m uv` (installed with `pip install --user uv`).

| Purpose | Command |
|---|---|
| Install / sync deps | `uv sync` |
| Test (fast, no Ollama) | `uv run pytest` |
| Test with real Chroma / Ollama | `uv run pytest -m integration` · `uv run pytest -m ollama` |
| E2E (Streamlit + Playwright, fake adapters) | `uv run pytest -m e2e` (first time: `uv run playwright install chromium`) |
| Lint | `uv run ruff check .` |
| Format | `uv run ruff format src tests` |
| Type-check | `uv run mypy` |
| Layer boundaries | `uv run lint-imports` |
| All checks | `uv run ruff check . && uv run mypy && uv run lint-imports && uv run pytest` |
| Run CLI | `uv run rag ingest`, `ask`, `list`, `delete` |
| Run UI | `uv run streamlit run src/rag/entrypoints/streamlit_app.py` (http://127.0.0.1:8501) |
| Run MCP server (stdio) | `uv run rag-mcp` · register: `claude mcp add rag -- uv run --directory <repo> rag-mcp` |
| Eval (needs Ollama + papers in `samples/`, see `eval/golden.yaml`) | `uv run rag eval [--set score_threshold=0.5]` |

Config: env vars prefixed `RAG_` or `.env.local` (copy `.env.example`). Defaults in `src/rag/config.py`.

## Directory Layout

```
my-first-rag/
├── src/rag/
│   ├── config.py          # Settings (pydantic-settings, RAG_ prefix)
│   ├── bootstrap.py       # composition root: real or fake adapters
│   ├── core/              # pure domain logic (no I/O) + ruff.toml bans
│   ├── services/          # use cases
│   ├── adapters/          # Ollama, Chroma, PyMuPDF, fakes
│   └── entrypoints/       # CLI, Streamlit, MCP server
├── tests/                 # mirrors src/rag/
├── docs/                  # PRD, architecture, plan, use cases, deliverables, setup, spike notes
├── tasks/todo.md          # task breakdown
├── data/                  # Chroma store (gitignored, rebuildable)
└── pyproject.toml         # deps + ruff, mypy, pytest, import-linter config
```
