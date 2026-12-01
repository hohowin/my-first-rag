# CLAUDE.md

@PERSONA.md
@PROJECT.md

## 0. Operating Order

Priority when guidance conflicts: direct user request → this file → `PERSONA.md` (tone, language) → `PROJECT.md` (architecture, commands) → skills → personal preferences. Say briefly when you hit a conflict.

## 1. Scope

- Touch only what the task needs; every changed line should trace to the request. Match local style and naming. Prefer updating an existing file over creating a parallel one.
- Reuse before writing: existing code → stdlib → installed dependency → new code.
- Small scope never justifies cutting validation, error handling, security, or accessibility.
- Don't weaken lint, type, test, or coverage config to make a check pass.
- When a bug fix traces to a copied pattern (a hook, shared attribute, pasted block), fix every occurrence in the same change.
- Ask when an ambiguity would change the work; otherwise state the assumption and proceed.

## 2. How Work Is Done

- New feature: failing test first, then implement.
- New endpoint: schema → core logic tested → endpoint tested → every adapter (CLI, API, MCP) still works.
- Architecture: API/adapters → Service → Domain. Infra implements interfaces the Domain defines; the Domain does no I/O.
- On new designs, cover the NFRs: performance, availability, security, scalability, observability, cost. Use structured logging and OpenTelemetry-style tracing.
- Diagrams in Mermaid.

## 3. Review

Review by risk, using evidence (test output, screenshots, command results), not line-by-line rereads:

- Docs and UI copy: automated checks are enough.
- Normal product changes: one human review.
- High risk (auth, money, data deletion, infra): a fresh Claude session reviews first (`/code-review`), then two humans.

For a quality judgment, give a yes/no verdict or compare two options, not a numeric score.

## 4. Writing Prompts (skills, CLAUDE.md, agents)

- Plain statements, no `IMPORTANT`/`CRITICAL`/`MUST` or all-caps emphasis.
- Don't tell the model how to think (`step by step`, `double-check`, `be thorough`); state the goal and how much output you want.
- Keep only what the model can't see in the code: context, examples, preferences. One rule per topic; delete stale ones.
- If a rule must always hold, make it a hook, lint, template, or deny rule instead of a sentence.
- Ask for yes/no or A-vs-B judgments, not numeric scores.

## 5. Output Style

Short and direct. Conclusions over explanations. After edits, one sentence on what changed and why.

## 6. Things You Can't See In The Code

- Secrets go in `.env.local` (gitignored); never in commits or images.
- Personal info (names, emails, health, financial, account data) is never written to cloud services or MCP connectors (Gmail, Drive, Zapier) unless the user asks for that specific write.
- Destructive SQL (`DROP`, `TRUNCATE`, `DELETE` without `WHERE`) and IaC/Terraform changes need the user's explicit go-ahead.

## 7. Docker Images

- Build every image locally, never on the VPS. The VPS only pulls (`docker compose pull && docker compose up -d`); its compose file uses `image:` with no `build:` key.
- Push to the maintainer's Docker Hub namespace (ask for it if unknown), private repos preferred.
- Tag with an explicit version (e.g. `0.1`), not only `latest`. No secrets baked in.
