import itertools
import random
import re

import pytest

from rag.core.chunking import ChunkingConfig, approx_tokens, chunk
from rag.core.models import Chunk, Page

DOC_ID = "b" * 64
FULLWIDTH_COMMA = chr(0xFF0C)  # written as chr(): ruff flags the literal (RUF001)
CFG = ChunkingConfig(chunk_size=50, overlap=15, min_fragment=10)


def run(pages: list[Page], cfg: ChunkingConfig = CFG) -> list[Chunk]:
    return chunk(pages, cfg, doc_id=DOC_ID, filename="paper.pdf")


def sentences(page: int, n: int) -> str:
    # Each sentence is ~10 approx tokens and every word is unique to its page.
    return " ".join(f"p{page}s{i} alpha{i} beta{i} gamma{i} delta{i}." for i in range(n))


def test_empty_and_blank_pages_yield_no_chunks() -> None:
    assert run([]) == []
    assert run([Page(number=1, text=""), Page(number=2, text="  \n\n ")]) == []


def test_short_page_is_one_chunk_with_metadata() -> None:
    chunks = run([Page(number=4, text="  A short page.  ")])
    assert len(chunks) == 1
    c = chunks[0]
    assert (c.doc_id, c.filename, c.page, c.chunk_index, c.text) == (
        DOC_ID,
        "paper.pdf",
        4,
        0,
        "A short page.",
    )


def test_chunk_index_is_sequential_across_pages() -> None:
    pages = [Page(number=n, text=sentences(n, 12)) for n in (1, 2, 3)]
    chunks = run(pages)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert [c.page for c in chunks] == sorted(c.page for c in chunks)


def test_consecutive_chunks_on_a_page_overlap() -> None:
    chunks = run([Page(number=1, text=sentences(1, 20))])
    assert len(chunks) >= 3
    for prev, nxt in itertools.pairwise(chunks):
        assert nxt.text.split()[0] in prev.text.split(), "next chunk should start inside previous"


def test_zero_overlap_means_no_shared_words() -> None:
    cfg = ChunkingConfig(chunk_size=50, overlap=0, min_fragment=10)
    chunks = run([Page(number=1, text=sentences(1, 20))], cfg)
    seen: set[str] = set()
    for c in chunks:
        words = set(c.text.split())
        assert not words & seen
        seen |= words


def test_trailing_fragment_is_merged_into_previous_chunk() -> None:
    # 10 sentences of ~10 tokens fill chunks of 50; one tiny word is left over.
    text = sentences(1, 10) + " tail"
    chunks = run([Page(number=1, text=text)])
    assert chunks[-1].text.endswith("tail")
    assert approx_tokens(chunks[-1].text) >= CFG.min_fragment


def test_fragment_check_ignores_overlap_carried_from_previous_chunk() -> None:
    # Overlap (60) > min_fragment (50): the tail's own new text must be measured, not the
    # overlap it starts with. Reproducer from the M1.1 code review.
    text = ("a" * 150 + ". ") * 11 + "tiny end."
    chunks = run([Page(number=1, text=text)], ChunkingConfig())
    assert len(chunks) == 1 or approx_tokens(chunks[-1].text) - ChunkingConfig().overlap >= 50
    assert chunks[-1].text.endswith("tiny end.")


def test_a_tiny_page_is_kept_even_below_min_fragment() -> None:
    chunks = run([Page(number=1, text="tiny")])
    assert [c.text for c in chunks] == ["tiny"]


def test_text_without_separators_is_hard_split() -> None:
    chunks = run([Page(number=1, text="x" * 1000)])
    assert len(chunks) > 1
    assert all(approx_tokens(c.text) <= CFG.chunk_size for c in chunks)
    assert "".join(c.text for c in chunks).count("x") >= 1000


def test_splits_on_paragraphs_before_sentences() -> None:
    para1 = sentences(1, 4)  # ~33 tokens: two paragraphs cannot share one 50-token chunk
    para2 = sentences(9, 4)
    chunks = run([Page(number=1, text=f"{para1}\n\n{para2}")])
    assert any(c.text == para1 for c in chunks)


def test_custom_token_counter_is_used() -> None:
    words = " ".join(f"w{i}" for i in range(30))
    cfg = ChunkingConfig(chunk_size=10, overlap=0, min_fragment=0)
    chunks = chunk(
        [Page(number=1, text=words)],
        cfg,
        doc_id=DOC_ID,
        filename="f.pdf",
        count_tokens=lambda s: len(s.split()),
    )
    assert [len(c.text.split()) for c in chunks] == [10, 10, 10]


@pytest.mark.parametrize("bad", [{"overlap": 50}, {"chunk_size": 0}, {"min_fragment": -1}])
def test_config_validation(bad: dict[str, int]) -> None:
    fields = {"chunk_size": 50, "overlap": 10, "min_fragment": 5} | bad
    with pytest.raises(ValueError):
        ChunkingConfig(**fields)


@pytest.mark.parametrize("seed", range(40))
def test_property_no_chunk_crosses_pages_and_nothing_is_lost(seed: int) -> None:
    rng = random.Random(seed)
    seps = [" ", " ", " ", ". ", "\n\n", "\n"]
    pages = []
    for n in range(1, rng.randint(1, 6) + 1):
        words = [f"p{n}w{i}" for i in range(rng.randint(0, 120))]
        text = "".join(w + rng.choice(seps) for w in words)
        pages.append(Page(number=n, text=text))
    cfg = ChunkingConfig(
        chunk_size=rng.randint(8, 80), overlap=rng.randint(0, 7), min_fragment=rng.randint(0, 7)
    )

    chunks = run(pages, cfg)

    for c in chunks:
        owners = {int(p) for p in re.findall(r"p(\d+)w\d+", c.text)}
        assert owners == {c.page}, f"chunk {c.chunk_index} mixes pages {owners}"
        assert approx_tokens(c.text) <= cfg.chunk_size + cfg.min_fragment
    for page in pages:
        expected = set(re.findall(r"p\d+w\d+", page.text))
        got = {w for c in chunks if c.page == page.number for w in re.findall(r"p\d+w\d+", c.text)}
        assert got == expected


# ---------- Chinese (FR-23) ----------


def test_cjk_characters_count_one_token_each() -> None:
    assert approx_tokens("检索增强生成") == 6
    assert approx_tokens("RAG 检索") == 2 + 1  # 2 CJK + ceil(4 other chars / 4)
    assert approx_tokens("检索。") == 3  # CJK punctuation is a token too


@pytest.mark.parametrize("text", ["", "a", "abcd", "Beam size=4, label smoothing 0.1.", "ε_ls"])
def test_non_cjk_estimate_is_unchanged(text: str) -> None:
    assert approx_tokens(text) == (len(text) + 3) // 4


@pytest.mark.parametrize("end", ["。", chr(0xFF01), chr(0xFF1F), chr(0xFF1B)])  # 。 ! ? ;
def test_a_chinese_page_splits_at_sentence_ends_into_full_chunks(end: str) -> None:
    # 24 tokens: 400 is not a multiple, so a character-level hard split would cut a sentence.
    sentence = f"检索增强生成能否用于知识密集型任务{FULLWIDTH_COMMA}开放域问答{end}"
    page = Page(number=1, text=sentence * 64)  # 1,536 characters
    cfg = ChunkingConfig(chunk_size=400, overlap=60, min_fragment=50)
    chunks = chunk([page], cfg, doc_id=DOC_ID, filename="zh.pdf")
    assert 4 <= len(chunks) <= 6
    assert all(approx_tokens(c.text) <= 400 for c in chunks)
    assert all(c.text.endswith(end) for c in chunks)  # no sentence is cut in half
