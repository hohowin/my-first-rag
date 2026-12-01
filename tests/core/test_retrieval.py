"""Rank fusion and similarity, checked against hand-computed values (FR-21)."""

import math

import pytest

from rag.core.retrieval import Bm25, chunk_key, cosine, hybrid_top_k, rrf_fuse, tokenize
from tests.helpers import DOC_A, make_chunk


def test_rrf_matches_hand_computed_scores() -> None:
    # k=60: a=1/61, b=1/62, c=1/63+1/61, d=1/62 -> c, a, then b and d tie
    assert rrf_fuse([["a", "b", "c"], ["c", "d"]]) == ["c", "a", "b", "d"]


def test_rrf_breaks_ties_by_first_appearance_across_rankings() -> None:
    assert rrf_fuse([["x"], ["y"]]) == ["x", "y"]
    assert rrf_fuse([["y"], ["x"]]) == ["y", "x"]


def test_rrf_k_controls_how_much_top_ranks_dominate() -> None:
    # a is rank 1 in one list; b is rank 4 in both: a=1/(k+1), b=2/(k+4)
    rankings = [["a", "x", "y", "b"], ["p", "q", "r", "b"]]
    assert rrf_fuse(rankings, k=60)[0] == "b"  # 2/64 > 1/61
    assert rrf_fuse(rankings, k=1)[0] == "a"  # 1/2 > 2/5


def test_rrf_handles_empty_input() -> None:
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], ["a"]]) == ["a"]


def test_hybrid_top_k_is_the_rrf_top_k_when_it_holds_the_best_vector_hit() -> None:
    assert hybrid_top_k(["a", "b", "c"], ["c", "d"], k=2) == ["c", "a"]


def test_hybrid_top_k_keeps_the_best_vector_hit_in_the_last_slot() -> None:
    # b and c are in both lists (~2/62 each) and outrank a (1/61), the best vector hit.
    assert hybrid_top_k(["a", "b", "c"], ["c", "b"], k=2) == ["c", "a"]
    assert hybrid_top_k(["a", "b", "c"], ["c", "b"], k=1) == ["a"]


def test_hybrid_top_k_without_vector_hits_is_plain_rrf() -> None:
    assert hybrid_top_k([], ["x", "y"], k=1) == ["x"]


def test_cosine() -> None:
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 2.0]) == pytest.approx(0.0)
    assert cosine([1.0, 1.0], [1.0, 0.0]) == pytest.approx(1 / math.sqrt(2))
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0  # zero vector: no similarity, no error


def test_chunk_key_identifies_a_chunk_within_the_store() -> None:
    assert chunk_key(make_chunk(chunk_index=3)) == (DOC_A, 3)
    assert chunk_key(make_chunk(chunk_index=3, page=9, text="other")) == (DOC_A, 3)


def test_tokenize_lowercases_and_splits_on_non_word_characters() -> None:
    assert tokenize("Beam size=4, label-smoothing (ε_ls) 0.1") == [
        "beam", "size", "4", "label", "smoothing", "ε_ls", "0", "1"
    ]  # fmt: skip
    assert tokenize("  ") == []


def test_bm25_matches_hand_computed_score() -> None:
    # N=2, n(c)=1: idf = ln((2-1+0.5)/(1+0.5) + 1) = ln 2. avgdl = 2.5.
    # doc 1: tf=2, dl=3 -> 2*2.5 / (2 + 1.5*(0.25 + 0.75*3/2.5)) = 5/3.725
    bm25 = Bm25([["a", "b"], ["b", "c", "c"]])
    assert bm25.scores(["c"]) == pytest.approx([0.0, math.log(2) * 5 / 3.725])


def test_bm25_rare_terms_outweigh_common_ones() -> None:
    bm25 = Bm25([["the", "beam", "size"], ["the", "model"], ["the", "data"]])
    common, rare = bm25.scores(["the"])[0], bm25.scores(["beam"])[0]
    assert 0 < common < rare


def test_bm25_unknown_terms_and_empty_corpus_score_zero() -> None:
    assert Bm25([["a"], ["b"]]).scores(["zzz"]) == [0.0, 0.0]
    assert Bm25([]).scores(["a"]) == []
    assert Bm25([[], []]).scores(["a"]) == [0.0, 0.0]  # avgdl 0 must not divide by zero


def test_tokenize_splits_chinese_into_bigrams_and_keeps_latin_words() -> None:
    assert tokenize("检索增强生成 RAG") == ["检索", "索增", "增强", "强生", "生成", "rag"]
    assert tokenize("用BERT编码") == ["用", "bert", "编码"]  # a one-character run stays whole
    comma = chr(0xFF0C)  # full-width; written as chr() because ruff flags the literal
    assert tokenize(f"模型{comma}训练。") == ["模型", "训练"]  # CJK punctuation is no token


def test_bm25_ranks_the_chinese_chunk_holding_a_queried_word_first() -> None:
    docs = ["我们使用注意力机制处理序列", "模型在八块显卡上训练三天", "检索器从维基百科查找文档"]
    bm25 = Bm25([tokenize(d) for d in docs])
    scores = bm25.scores(tokenize("训练了多久"))
    assert max(range(3), key=scores.__getitem__) == 1
