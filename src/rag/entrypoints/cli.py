"""`rag` command-line interface."""

import functools
import hashlib
import json
import textwrap
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn
from rich.table import Table

from rag.bootstrap import Command, Container, build, health
from rag.config import Settings
from rag.core.models import AnswerStatus, NotFoundReason, RagError, short_id
from rag.entrypoints.messages import ingest_message, pages
from rag.services.eval import TARGETS, parse_golden

app = typer.Typer(no_args_is_help=True, help="Chat with your PDFs, locally.")
console = Console()
err = Console(stderr=True)


@app.callback()
def main() -> None:
    """Chat with your PDFs, locally."""


def _fail(exc: Exception) -> NoReturn:
    err.print(f"Error: {exc}", style="red", markup=False)
    raise typer.Exit(1) from exc


def _user_errors[**P](fn: Callable[P, None]) -> Callable[P, None]:
    """Bad RAG_* settings and every RagError become one 'Error: ...' line and exit 1."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            fn(*args, **kwargs)
        except (ValidationError, RagError) as exc:
            _fail(exc)

    return wrapper


def _build(command: Command | None) -> Container:
    """Wire the app; for commands that use Ollama, check it first (US-010), before the
    slow store import, so a dead Ollama fails fast."""
    settings = Settings()
    if command is not None:
        health(settings, command)
    return build(settings)


@app.command()
@_user_errors
def ingest(
    path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="PDF file to index."),
    ],
) -> None:
    """Index a PDF so it can be asked about."""
    container = _build("ingest")
    container.ingest.check_size(path.stat().st_size)  # before reading it into memory
    data = path.read_bytes()
    with Progress(
        TextColumn("Embedding"), BarColumn(), MofNCompleteColumn(), console=console, transient=True
    ) as progress:
        task = progress.add_task("embed", total=None)
        result = container.ingest.ingest(
            data,
            path.name,
            on_progress=lambda done, total: progress.update(task, completed=done, total=total),
        )
    console.print(ingest_message(path.name, result)[1], markup=False)


@app.command()
@_user_errors
def ask(
    question: Annotated[str, typer.Argument(help="Question about your indexed PDFs.")],
    doc: Annotated[
        str | None,
        typer.Option("--doc", help="Restrict retrieval to one doc_id or its first 8+ characters."),
    ] = None,
) -> None:
    """Ask a question; the answer streams, then its status and the retrieved chunks."""
    stream = _build("ask").ask.ask(question, doc_id=doc)
    try:
        for token in stream:
            console.print(token, end="", markup=False, highlight=False, soft_wrap=True)
    finally:
        console.print()  # end the streamed line, also before an error message

    answer = stream.answer
    if answer.reason is NotFoundReason.MODEL_DECLINED:
        console.print(answer.text, markup=False)  # the stream showed only the bare token
    style = {
        AnswerStatus.ANSWERED: "green",
        AnswerStatus.NOT_FOUND: "yellow",
        AnswerStatus.UNVERIFIED: "red",
    }[answer.status]
    line = f"status: {answer.status}"
    if answer.citations:
        line += " | cited pages: " + pages(answer.citations)
    if answer.invalid_citations:
        line += " | not in retrieved chunks: " + pages(answer.invalid_citations)
    console.print(line, style=style, markup=False)

    if stream.sources:
        table = Table(title="Sources", show_edge=False)
        for col in ("#", "file", "page", "score", "excerpt"):
            table.add_column(col)
        for i, s in enumerate(stream.sources, 1):
            c = s.chunk
            excerpt = textwrap.shorten(c.text, width=60, placeholder="...")
            table.add_row(str(i), c.filename, f"p. {c.page}", f"{s.score:.3f}", excerpt)
        console.print(table)


@app.command("list")
@_user_errors
def list_docs() -> None:
    """Show indexed PDFs."""
    docs = _build(None).library.list()
    if not docs:
        console.print("No documents indexed")
        return
    table = Table(show_edge=False)
    for col in ("doc_id", "file", "pages", "chunks"):
        table.add_column(col)
    for d in docs:
        table.add_row(short_id(d.doc_id), d.filename, str(d.page_count), str(d.chunk_count))
    console.print(table)


@app.command()
@_user_errors
def delete(
    doc_id: Annotated[str, typer.Argument(help="doc_id or its first 8+ characters.")],
) -> None:
    """Remove an indexed PDF and all its chunks."""
    doc = _build(None).library.delete(doc_id)
    console.print(
        f"Deleted {doc.filename} (doc_id={short_id(doc.doc_id)}, {doc.chunk_count} chunks)",
        markup=False,
    )


# Settings that change the stored vectors. `adapters` picks the embedder (fake or real), and
# the store refuses to mix embedders in one collection.
_CHUNK_KEYS = (
    "adapters",
    "embed_model",
    "chunk_size",
    "overlap",
    "min_fragment",
    "ocr",
    "ocr_lang",
)
# Settings that change what eval measures; their hash names the result file.
_EVAL_KEYS = (
    *_CHUNK_KEYS,
    "llm_model",
    "top_k",
    "score_threshold",
    "temperature",
    "num_ctx",
    "retrieval",
    "hybrid_candidates",
    "embed_on_cpu",  # changes latency
)


def _short_hash(values: dict[str, object]) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:8]


def eval_collection(settings: Settings) -> str:
    """One collection per embedder and chunking config: re-chunking never touches the main
    store, and an unchanged config re-uses its already embedded documents."""
    return f"eval-{_short_hash({k: getattr(settings, k) for k in _CHUNK_KEYS})}"


@app.command("eval")
@_user_errors
def eval_cmd(
    golden: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, readable=True, help="Golden set YAML.")
    ] = Path("eval/golden.yaml"),
    overrides: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override a setting, e.g. --set score_threshold=0.45."),
    ] = None,
    out: Annotated[Path, typer.Option(help="Directory for result JSON.")] = Path("eval/results"),
    store: Annotated[Path, typer.Option(help="Eval-only Chroma store.")] = Path("data/eval"),
) -> None:
    """Score the golden set: hit@k, citation validity, refusal, latency (US-015)."""
    malformed = [o for o in overrides or [] if "=" not in o]
    if malformed:
        raise typer.BadParameter(f"expected key=value, got {malformed[0]!r}", param_hint="--set")
    sets = dict(o.split("=", 1) for o in overrides or [])
    unknown = sorted(set(sets) - set(Settings.model_fields))
    if unknown:
        raise typer.BadParameter(f"unknown setting(s): {', '.join(unknown)}", param_hint="--set")
    base = Settings(**sets)  # type: ignore[arg-type]  # pydantic coerces the strings
    config = {k: getattr(base, k) for k in _EVAL_KEYS}
    settings = base.model_copy(update={"chroma_path": store, "collection": eval_collection(base)})
    health(settings, "eval")
    gold = parse_golden(golden.read_text(encoding="utf-8"))  # GoldenSetError is a RagError
    try:
        files = {d: Path(d).read_bytes() for d in gold.docs}
    except OSError as exc:  # a golden doc is missing, e.g. samples/ not downloaded
        _fail(exc)
    container = build(settings)
    with Progress(
        TextColumn("Evaluating"), BarColumn(), MofNCompleteColumn(), console=console, transient=True
    ) as progress:
        task = progress.add_task("eval", total=len(gold.items))
        report = container.eval.run(
            gold, files, on_item=lambda done, total: progress.update(task, completed=done)
        )

    m = report.metrics
    table = Table(title=f"Eval ({len(report.results)} questions)", show_edge=False)
    for col in ("metric", "value", "target", "pass"):
        table.add_column(col)
    for key, label in (
        ("hit_at_k", f"hit@{settings.top_k}"),
        ("citation_validity", "citation validity"),
        ("refusal_correctness", "refusal correctness"),
    ):
        ok = m[key] >= TARGETS[key]
        table.add_row(label, f"{m[key]:.0%}", f">= {TARGETS[key]:.0%}", "yes" if ok else "NO")
    table.add_row("latency p50 / p95", f"{m['latency_p50_ms'] / 1000:.1f} s / "
                  f"{m['latency_p95_ms'] / 1000:.1f} s", "-", "-")  # fmt: skip
    console.print(table)
    errors = [r for r in report.results if r.error]
    if errors:
        console.print(f"{len(errors)} item(s) errored; first: {errors[0].error}", markup=False)

    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = out / f"{stamp}-{_short_hash(config)}.json"
    payload = {
        "created_utc": stamp,
        "golden": str(golden),
        "config": config,
        "metrics": m,
        "targets": TARGETS,
        "results": [asdict(r) for r in report.results],
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    console.print(f"Wrote {path}", markup=False)
