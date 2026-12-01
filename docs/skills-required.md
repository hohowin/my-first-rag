# Skills Required — Audit

> Historical audit from the planning phase (2026-11-28). Several skills it lists were removed before the repo went public; [skills.md](skills.md) has the current set.

| Skill | Date run | Project |
|---|---|---|
| `/skills-required` | 2026-11-28 | my-first-rag — Chat with Your PDFs |

Stack reference: Python 3.12, uv, Streamlit, Typer, PyMuPDF, Ollama (`qwen3:4b-instruct`, `nomic-embed-text`), Chroma, pydantic-settings, structlog, OpenTelemetry, ruff, mypy, pytest, pytest-playwright, GitHub Actions, and Mermaid docs. See [architecture.md §9](architecture.md).

## Prune table

| Skill | Installed path | Assessment | Reason |
|-------|---------------|------------|--------|
| `grill-me` | `.claude/skills/grill-me/` | Relevant | Planning workflow; used for this project |
| `prd` | `.claude/skills/prd/` | Relevant | Generated `docs/prd.md` |
| `architecture` | `.claude/skills/architecture/` | Relevant | Generated `docs/architecture.md` |
| `plan` | `.claude/skills/plan/` | Relevant | Generated `docs/plan.md` |
| `usecase` | `.claude/skills/usecase/` | Relevant | Generated `docs/use-cases.md` |
| `deliverables` | `.claude/skills/deliverables/` | Relevant | Generated `docs/deliverables.md` |
| `tasks` | `.claude/skills/tasks/` | Relevant | Generated `tasks/todo.md` |
| `q` | `.claude/skills/q/` | Relevant | Context refresh |
| `skills-required` | `.claude/skills/skills-required/` | Relevant | This audit |
| `find-skills` | `.claude/skills/find-skills/` | Relevant | Needed to install suggestions |
| `design-doc-mermaid` | `.claude/skills/design-doc-mermaid/` | Relevant | All diagrams are Mermaid (CLAUDE.md §2) |
| `playwright-e2e` | `.claude/skills/playwright-e2e/` | Relevant | E2E-1..3; patterns transfer to pytest-playwright, though the examples are TypeScript |
| `github-actions-templates` | `.claude/skills/github-actions-templates/` | Relevant | Task 15 CI workflow |
| `pr-review` | `.claude/skills/pr-review/` | Relevant | Slice checkpoints |
| `agent-browser` | `.claude/skills/agent-browser/` | Borderline | Exploratory checks of the Streamlit UI only; Playwright is the gate |
| `full-output-enforcement` | `.claude/skills/full-output-enforcement/` | Borderline | Generic utility, not stack-specific |
| `ui-ux-pro-max` | `.claude/skills/ui-ux-pro-max/` | Borderline | Streamlit has limited styling, but UX review of the single page may help |
| `impeccable` | `.claude/skills/impeccable/` | Borderline | Same as above: an audit/clarify pass on the Streamlit page |
| `minimalist-ui` | `.claude/skills/minimalist-ui/` | Borderline | Could guide a Streamlit theme; mostly targets custom CSS sites |
| `emil-design-eng` | `.claude/skills/emil-design-eng/` | Borderline | UI polish philosophy; little leverage inside Streamlit |
| `express-production` | `.claude/skills/express-production/` | **Irrelevant** | Express.js / Node; the project is Python |
| `brandkit` | `.claude/skills/brandkit/` | **Irrelevant** | Brand identity image boards; no branding work |
| `imagegen-frontend-mobile` | `.claude/skills/imagegen-frontend-mobile/` | **Irrelevant** | Mobile app screens; no mobile app |
| `imagegen-frontend-web` | `.claude/skills/imagegen-frontend-web/` | **Irrelevant** | Landing-page section images; no marketing site |
| `image-to-code` | `.claude/skills/image-to-code/` | **Irrelevant** | Website image-to-code; Streamlit is not hand-coded HTML/CSS |
| `gpt-taste` | `.claude/skills/gpt-taste/` | **Irrelevant** | GSAP/AIDA landing pages; not applicable |
| `high-end-visual-design` | `.claude/skills/high-end-visual-design/` | **Irrelevant** | Agency-style websites; not applicable |
| `design-taste-frontend` | `.claude/skills/design-taste-frontend/` | **Irrelevant** | Landing pages/portfolios; not applicable |
| `industrial-brutalist-ui` | `.claude/skills/industrial-brutalist-ui/` | **Irrelevant** | Aesthetic for custom web UIs; not applicable |
| `stitch-design-taste` | `.claude/skills/stitch-design-taste/` | **Irrelevant** | Google Stitch DESIGN.md; not used |
| `redesign-existing-projects` | `.claude/skills/redesign-existing-projects/` | **Irrelevant** | No existing site to redesign |
| `web-visual-effects` | `.claude/skills/web-visual-effects/` | **Irrelevant** | WebGL/3D effects; not applicable |
| `motion` | `.claude/skills/motion/` | **Irrelevant** | Motion graphics/video; not applicable |

Already available globally (not suggested): `python-testing-patterns`, `pytest-coverage`, `python-design-patterns`, `security-review`, `code-review`, `simplify`, `github-actions-templates`.

## Suggestion table

| Priority | Skill | Why this project needs it | Install command |
|----------|-------|--------------------------|-----------------|
| High | `developing-with-streamlit` (streamlit/agent-skills, official) | Streamlit UI: `st.write_stream`, session state, `cache_resource`, file upload (Tasks 11–12) | `npx skills add streamlit/agent-skills -s developing-with-streamlit -y` |
| High | `chroma-local` (chroma-core/agent-skills, official) | Embedded `PersistentClient`, metadata filters, cosine space (Tasks 3, 10) | `npx skills add chroma-core/agent-skills -s chroma-local -y` |
| High | `pydantic` (pydantic/skills, official) | Domain models and `pydantic-settings` config (Tasks 1–2) | `npx skills add pydantic/skills -s pydantic -y` |
| High | `typer` (fastapi/typer, official) | CLI entrypoint (Tasks 3–4, 10, 13) | `npx skills add fastapi/typer -s typer -y` |
| High | `python-uv` (mindrally/skills) | `uv` project and lockfile workflow (Task 1) | `npx skills add mindrally/skills -s python-uv -y` |
| Medium | `rag-eval` (nvidia/skills) | Ideas for the golden-set eval design (Task 13); our metrics stay binary/page-based | `npx skills add nvidia/skills -s rag-eval -y` |
| Medium | `opentelemetry` (grafana/skills) | Span/exporter setup (Task 14); generic, not Python-specific | `npx skills add grafana/skills -s opentelemetry -y` |
| Medium | `debugging-streamlit` (streamlit/streamlit, official) | Rerun and state bugs during E2E work | `npx skills add streamlit/streamlit -s debugging-streamlit -y` |
| Low | `rag-implementation` (wshobson/agents) | General RAG patterns reference; partially overlaps the decisions already locked | `npx skills add wshobson/agents -s rag-implementation -y` |
| Low | `ollama` (rawveg/skillsforge-marketplace) | Ollama API reference; low install count, so verify quality first | `npx skills add rawveg/skillsforge-marketplace -s ollama -y` |

## Summary

33 project skills were audited:
- 14 are relevant, mostly the planning workflow plus Mermaid, Playwright, CI, and review.
- 6 are borderline: UI polish and generic utilities.
- 13 are irrelevant: web/mobile/brand design and image skills, Express.js, and motion. They are proposed for removal pending confirmation.

10 new skills were suggested.

**Applied on 2026-11-28:**
- All 13 irrelevant skills were removed: 10 via `npx skills remove`, and 3 unmanaged ones (`express-production`, `web-visual-effects`, `motion`) via `git rm`.
- The 5 high-fit skills were installed project-locally: `developing-with-streamlit`, `chroma-local`, `pydantic`, `typer`, `python-uv`.

Coverage now spans planning, testing, CI, and the core runtime stack. The medium-fit `rag-eval`, `opentelemetry`, and `debugging-streamlit` are not installed; revisit them before Tasks 13–14 and 11 respectively.
