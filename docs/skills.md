# Claude Code skills in this repo

The skills installed in `.claude/skills/` for my-first-rag, grouped by what they are used for. Invoke one with `/skill-name`.

For the original audit of the stack, see [skills-required.md](skills-required.md).

## Documentation

The planning documents in `docs/` (PRD, architecture, plan, use cases, deliverables) and `tasks/todo.md` were generated with an interview-driven planning workflow that is not part of this repo.

| Skill | What it does |
|---|---|
| `design-doc-mermaid` | Draws Mermaid diagrams from text or code. |

## Python stack

| Skill | What it does |
|---|---|
| `python-uv` | Dependency management with `uv`. |
| `pydantic` | Data models and validation (`core/models.py`, `config.py`). |
| `typer` | CLI conventions (`entrypoints/cli.py`). |
| `developing-with-streamlit` | Streamlit reference docs matched to the installed version (`entrypoints/streamlit_app.py`). |
| `chroma-local` | Local, persistent Chroma (`adapters/store_chroma.py`). |

## Testing, CI and review

| Skill | What it does |
|---|---|
| `playwright-e2e` | E2E patterns. The examples are TypeScript; this repo uses pytest-playwright in `tests/e2e/`. |
| `github-actions-templates` | GitHub Actions workflows (`.github/workflows/ci.yml`). |
| `pr-review` | Reviews a diff for security, performance and correctness. |
| `agent-browser` | Drives a browser for exploratory checks of the UI. Playwright tests remain the gate. |

Checkpoints also use Claude Code's built-in `/code-review`, `/simplify` and `/security-review`. These are not files in this repo.

## Tooling

| Skill | What it does |
|---|---|
| `q` | Re-reads `CLAUDE.md`, `PROJECT.md` and `PERSONA.md` mid-session. |

## Installing and removing skills

Skills are installed per project, never globally. The skills CLI does three things:

- stores the files in `.agents/skills/<name>/`;
- links them into `.claude/skills/<name>`;
- records them in `skills-lock.json`.

Run these from the repo root:

```bash
npx skills add <owner/repo> -s <skill-name> -y   # install (no -g)
npx skills remove <skill-name> -y                # remove
```

After any change, `ls .agents/skills`, `ls .claude/skills` and the keys in `skills-lock.json` should list the same CLI-managed skills.

Skills that are not in `skills-lock.json` are not managed by the CLI; `q` is one of them.
