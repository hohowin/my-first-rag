"""Page-aware recursive chunker (FR-2). Pure: no I/O.

Each page is split on paragraph, then sentence, then word boundaries into pieces that fit
`chunk_size`. Pieces are packed greedily into chunks, each new chunk re-using up to `overlap`
tokens of trailing pieces from the previous one. A trailing chunk smaller than
`min_fragment` is folded into its predecessor. Chunks never cross pages.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rag.core.models import Chunk, Page
from rag.core.text import CJK_CHAR

TokenCounter = Callable[[str], int]

# Chinese sentence ends: "。" and the full-width ! ? ; (as chr(): ruff flags the literals).
# Chinese has no spaces, so without them a page would be cut mid-sentence. English never
# contains them, so English splits are unchanged.
_ZH_ENDS = ("。", chr(0xFF01), chr(0xFF1F), chr(0xFF1B))
SEPARATORS: tuple[str, ...] = ("\n\n", ". ", *_ZH_ENDS, " ")


def approx_tokens(text: str) -> int:
    """Default token estimate (PRD OQ-4): one token per CJK character, ~4 characters per
    token for everything else, rounded up. Text without CJK is estimated as before."""
    if text.isascii():  # O(1) in CPython: most English text skips the regex scan
        return (len(text) + 3) // 4
    cjk = sum(1 for _ in CJK_CHAR.finditer(text))
    return cjk + (len(text) - cjk + 3) // 4


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    chunk_size: int = 400
    overlap: int = 60
    min_fragment: int = 50

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size")
        if self.min_fragment < 0:
            raise ValueError("min_fragment must be >= 0")


def chunk(
    pages: Sequence[Page],
    cfg: ChunkingConfig,
    *,
    doc_id: str,
    filename: str,
    count_tokens: TokenCounter = approx_tokens,
) -> list[Chunk]:
    out: list[Chunk] = []
    for page in pages:
        for text in _chunk_page(page.text, cfg, count_tokens):
            out.append(
                Chunk(
                    doc_id=doc_id,
                    filename=filename,
                    page=page.number,
                    chunk_index=len(out),
                    text=text,
                )
            )
    return out


def _chunk_page(text: str, cfg: ChunkingConfig, count: TokenCounter) -> list[str]:
    if not text.strip():
        return []
    pieces = _split(text, SEPARATORS, cfg.chunk_size, count)
    toks = [count(p) for p in pieces]
    spans = _pack(toks, cfg)

    if len(spans) > 1:
        (prev_start, prev_end), (_, last_end) = spans[-2], spans[-1]
        # Measure only the tail's new text; its leading overlap already lives in prev.
        if count("".join(pieces[prev_end:last_end]).strip()) < cfg.min_fragment:
            spans[-2:] = [(prev_start, last_end)]

    texts = ("".join(pieces[s:e]).strip() for s, e in spans)
    return [t for t in texts if t]


def _pack(toks: list[int], cfg: ChunkingConfig) -> list[tuple[int, int]]:
    """Greedy packing of piece indices into [start, end) spans with trailing overlap."""
    spans: list[tuple[int, int]] = []
    start, total = 0, 0
    for i, t in enumerate(toks):
        if i > start and total + t > cfg.chunk_size:
            spans.append((start, i))
            # Step back over trailing pieces that fit in the overlap budget.
            # j stays > start so every chunk makes progress.
            j, carried = i, 0
            while j - 1 > start and carried + toks[j - 1] <= cfg.overlap:
                j -= 1
                carried += toks[j]
            start, total = j, carried
            while start < i and total + t > cfg.chunk_size:
                total -= toks[start]
                start += 1
        total += t
    spans.append((start, len(toks)))
    return spans


def _split(text: str, seps: tuple[str, ...], size: int, count: TokenCounter) -> list[str]:
    """Split into pieces of at most `size` tokens. Separators stay attached, so
    "".join(pieces) == text."""
    if count(text) <= size:
        return [text]
    if not seps:
        return _hard_split(text, size, count)
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split(text, rest, size, count)
    pieces = [p + sep for p in parts[:-1]] + [parts[-1]]
    out: list[str] = []
    for p in pieces:
        if p:
            out.extend(_split(p, rest, size, count))
    return out


def _hard_split(text: str, size: int, count: TokenCounter) -> list[str]:
    """Last resort for text with no separators: longest prefixes that fit."""
    out: list[str] = []
    while text:
        lo, hi = 1, len(text)
        while lo < hi:  # largest prefix length with count <= size
            mid = (lo + hi + 1) // 2
            if count(text[:mid]) <= size:
                lo = mid
            else:
                hi = mid - 1
        out.append(text[:lo])
        text = text[lo:]
    return out
