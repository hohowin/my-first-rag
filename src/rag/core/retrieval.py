"""Retrieval math shared by the ask path and the store adapters (FR-21). Pure: no I/O."""

import math
import re
from collections import Counter
from collections.abc import Hashable, Sequence

from rag.core.models import Chunk
from rag.core.text import CJK_LETTERS

RRF_K = 60  # the constant from Cormack et al. (2009); damps the weight of top ranks
# Group 1: a run of CJK letters; group 2: a run of other word characters.
_TOKEN = re.compile(rf"([{CJK_LETTERS}]+)|([^\W{CJK_LETTERS}]+)")


def rrf_fuse[K: Hashable](rankings: Sequence[Sequence[K]], k: int = RRF_K) -> list[K]:
    """Reciprocal Rank Fusion: each item scores sum(1 / (k + rank)) over the rankings it
    appears in (rank is 1-based). Uses ranks only, so rankings with incomparable scores
    (cosine, BM25) fuse without rescaling. Ties keep the order of first appearance."""
    scores: dict[K, float] = {}  # insertion order = first appearance
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: scores[item], reverse=True)  # stable sort


def hybrid_top_k[K: Hashable](vector: Sequence[K], keyword: Sequence[K], k: int) -> list[K]:
    """Top-k by RRF over the vector and keyword rankings. The best vector hit always stays
    (in the last slot if RRF ranked it lower): the gate reads the best cosine, so hybrid
    must never refuse what vector retrieval alone would answer."""
    order = rrf_fuse([vector, keyword])[:k]
    if vector and k > 0 and vector[0] not in order:
        order = [*order[: k - 1], vector[0]]
    return order


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity; 0.0 when either vector is all zeros."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def chunk_key(chunk: Chunk) -> tuple[str, int]:
    """A chunk's identity in the store: one Document never repeats a chunk_index."""
    return (chunk.doc_id, chunk.chunk_index)


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens for keyword matching. No stemming or stopwords: BM25's idf
    already discounts common words, and exact terms are what keyword search is for.

    Chinese has no spaces, so a CJK run becomes overlapping character bigrams ("检索增强"
    gives 检索, 索增, 增强), which match two-character words without a dictionary; a
    one-character run stays whole."""
    tokens: list[str] = []
    for cjk, word in _TOKEN.findall(text.lower()):
        if len(cjk) > 1:
            tokens += [cjk[i : i + 2] for i in range(len(cjk) - 1)]
        else:
            tokens.append(cjk or word)
    return tokens


class Bm25:
    """Okapi BM25 over pre-tokenised documents, with the Lucene idf
    ln(1 + (N - n + 0.5) / (n + 0.5)), which stays positive for terms in most documents."""

    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._tfs = [Counter(doc) for doc in docs]
        avgdl = sum(map(len, docs)) / len(docs) if docs else 0.0
        # Length normalisation is fixed per document, so it is computed once here.
        self._norms = [k1 * (1 - b + b * len(doc) / avgdl) if avgdl else 0.0 for doc in docs]
        df = Counter(term for tf in self._tfs for term in tf)
        n = len(docs)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: Sequence[str]) -> list[float]:
        """One score per document, in document order; 0.0 if no query term occurs."""
        k1 = self._k1
        return [
            sum(self._idf[t] * tf[t] * (k1 + 1) / (tf[t] + norm) for t in query if tf[t])
            for tf, norm in zip(self._tfs, self._norms, strict=True)
        ]
