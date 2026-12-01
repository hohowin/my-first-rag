from collections.abc import Iterator

import pytest

from rag.adapters.fakes import FakeLLM, HashEmbedder, InMemoryStore
from rag.core.grounding import build_prompt
from rag.core.models import (
    AnswerStatus,
    Chunk,
    DocumentNotFoundError,
    EmptyQuestionError,
    NotFoundReason,
    OllamaUnavailableError,
)
from rag.services.ask import NO_DOCUMENTS, NO_RELEVANT_CONTENT, AskService
from tests.helpers import DOC_A, DOC_B, ScriptedKeywordIndex, seed_doc

EMB = HashEmbedder()
PAGES = {
    3: "accuracy improves by 4.2 percent",
    7: "benchmarks are ImageNet and COCO",
    9: "training takes 12 hours",
}


class SpyLLM(FakeLLM):
    """FakeLLM that records calls; optionally replies with a fixed script instead."""

    def __init__(self, script: list[str] | None = None, fail_after: int | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.script = script
        self.fail_after = fail_after

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        self.calls.append((system, prompt))
        tokens = iter(self.script) if self.script is not None else super().stream(system, prompt)
        for i, token in enumerate(tokens):
            if self.fail_after is not None and i == self.fail_after:
                raise OllamaUnavailableError("connection dropped")
            yield token


def make(
    llm: SpyLLM | None = None,
    top_k: int = 4,
    threshold: float = 0.0,
    seed: bool = True,
    keyword: ScriptedKeywordIndex | None = None,
    candidates: int | None = None,
) -> tuple[AskService, InMemoryStore, SpyLLM]:
    store, spy = InMemoryStore(), llm or SpyLLM()
    if seed:
        seed_doc(store, DOC_A, PAGES)
    svc = AskService(
        embedder=EMB,
        store=store,
        llm=spy,
        top_k=top_k,
        score_threshold=threshold,
        keyword_index=keyword,
        candidates=candidates,
    )
    return svc, store, spy


# ---------- happy path ----------


def test_answered_with_valid_citation_of_top_chunk() -> None:
    svc, _, _ = make()
    stream = svc.ask("which benchmarks are used")
    text = "".join(stream)
    assert stream.sources[0].chunk.page == 7
    assert "[p. 7]" in text
    answer = stream.answer
    assert answer.status is AnswerStatus.ANSWERED
    assert answer.text == text
    assert [c.page for c in answer.citations] == [7]
    assert answer.sources == tuple(stream.sources)


def test_sources_respect_top_k_and_are_best_first() -> None:
    svc, _, _ = make(top_k=2)
    stream = svc.ask("benchmarks")
    assert len(stream.sources) == 2
    assert stream.sources[0].score >= stream.sources[1].score


def test_doc_filter_restricts_retrieval() -> None:
    svc, store, _ = make()
    seed_doc(store, DOC_B, {1: "benchmarks in the other paper"})
    stream = svc.ask("benchmarks", doc_id=DOC_B)
    assert {s.chunk.doc_id for s in stream.sources} == {DOC_B}


def test_llm_gets_the_core_grounded_prompt() -> None:
    svc, _, llm = make()
    stream = svc.ask("which benchmarks are used")
    "".join(stream)
    prompt = build_prompt("which benchmarks are used", stream.sources)
    assert llm.calls == [(prompt.system, prompt.user)]


# ---------- gate ----------


def test_gate_failure_makes_zero_llm_calls() -> None:
    svc, _, llm = make(threshold=0.99)
    stream = svc.ask("something unrelated entirely")
    assert "".join(stream) == NO_RELEVANT_CONTENT
    assert stream.answer.status is AnswerStatus.NOT_FOUND
    assert stream.answer.reason is NotFoundReason.BELOW_THRESHOLD
    assert stream.sources == ()  # below-threshold chunks are not presented as sources
    assert llm.calls == []


def test_empty_store_is_not_found_with_no_documents_message() -> None:
    svc, _, llm = make(seed=False, threshold=0.5)
    stream = svc.ask("anything")
    assert "".join(stream) == NO_DOCUMENTS
    assert stream.answer.status is AnswerStatus.NOT_FOUND
    assert stream.answer.reason is NotFoundReason.NO_DOCUMENTS
    assert stream.sources == ()
    assert llm.calls == []


@pytest.mark.parametrize("question", ["", "  \n\t "])
def test_blank_question_is_rejected_before_any_work(question: str) -> None:
    svc, _, llm = make()
    with pytest.raises(EmptyQuestionError, match="The question is empty"):
        svc.ask(question)
    assert llm.calls == []


def test_unknown_doc_id_raises_document_not_found() -> None:
    svc, _, llm = make()
    with pytest.raises(DocumentNotFoundError):
        svc.ask("benchmarks", doc_id="c" * 64)
    assert llm.calls == []


# ---------- validation after the stream ----------


def test_model_saying_not_found_is_not_found() -> None:
    svc, _, _ = make(llm=SpyLLM(script=["NOT", "_FOUND"]))
    stream = svc.ask("benchmarks")
    "".join(stream)
    answer = stream.answer
    assert answer.status is AnswerStatus.NOT_FOUND
    assert answer.reason is NotFoundReason.MODEL_DECLINED
    assert answer.text == NO_RELEVANT_CONTENT


def test_citation_of_unretrieved_page_is_unverified() -> None:
    svc, _, _ = make(llm=SpyLLM(script=["It is ImageNet ", "[p. 99]."]))
    stream = svc.ask("benchmarks")
    "".join(stream)
    assert stream.answer.status is AnswerStatus.UNVERIFIED
    assert [c.page for c in stream.answer.invalid_citations] == [99]


def test_answer_without_citations_is_unverified() -> None:
    svc, _, _ = make(llm=SpyLLM(script=["It is ImageNet."]))
    stream = svc.ask("benchmarks")
    "".join(stream)
    assert stream.answer.status is AnswerStatus.UNVERIFIED


def test_stream_abandoned_midway_is_unverified() -> None:
    svc, _, _ = make()
    stream = svc.ask("benchmarks")
    next(iter(stream))  # consumer stops after one token
    assert stream.answer.status is AnswerStatus.UNVERIFIED


def test_stream_error_midway_is_unverified_and_reraised() -> None:
    svc, _, _ = make(llm=SpyLLM(fail_after=2))
    stream = svc.ask("benchmarks")
    with pytest.raises(OllamaUnavailableError):
        "".join(stream)
    assert stream.answer.status is AnswerStatus.UNVERIFIED


def test_stream_is_single_use() -> None:
    svc, _, _ = make()
    stream = svc.ask("benchmarks")
    "".join(stream)
    with pytest.raises(RuntimeError, match="once"):
        list(stream)


def test_only_chunks_at_or_above_threshold_reach_the_llm_and_sources() -> None:
    # Hash-embedder scores for this question: page 7 high, pages 3 and 9 near zero.
    svc, _, llm = make(threshold=0.3)
    stream = svc.ask("benchmarks are ImageNet and COCO")
    "".join(stream)
    assert [s.chunk.page for s in stream.sources] == [7]
    assert all(s.score >= 0.3 for s in stream.answer.sources)
    ((_, user),) = llm.calls
    assert 'page="7"' in user
    assert 'page="3"' not in user
    assert 'page="9"' not in user


# ---------- hybrid retrieval (FR-21) ----------


def stored(store: InMemoryStore, page: int) -> Chunk:
    """The chunk the store holds for `page`."""
    return next(c for c in store.all_chunks() if c.page == page)


def make_hybrid(
    pages: list[int], top_k: int = 2, candidates: int = 1, threshold: float = 0.1
) -> tuple[AskService, InMemoryStore, ScriptedKeywordIndex]:
    """Seeded with PAGES; the keyword index ranks the chunks of `pages`, in that order."""
    keyword = ScriptedKeywordIndex()
    svc, store, _ = make(top_k=top_k, threshold=threshold, keyword=keyword, candidates=candidates)
    keyword.ranking = [stored(store, p) for p in pages]
    return svc, store, keyword


def test_hybrid_adds_a_keyword_only_chunk_that_passes_the_cosine_gate() -> None:
    # One vector candidate (page 7); the keyword index alone finds page 9, which shares
    # the word "training" with the question, so its cosine clears the gate.
    svc, _, _ = make_hybrid([9])
    stream = svc.ask("which benchmarks are used in training")
    "".join(stream)
    assert [s.chunk.page for s in stream.sources] == [7, 9]
    assert all(s.score >= 0.1 for s in stream.sources)


def test_hybrid_keyword_only_chunk_below_the_gate_is_retrieved_but_not_context() -> None:
    # Page 3 shares no word with the question: retrieved (for eval) but never context.
    svc, _, _ = make_hybrid([3])
    stream = svc.ask("which benchmarks are used")
    "".join(stream)
    assert [r.chunk.page for r in stream.retrieved] == [7, 3]
    assert stream.retrieved[1].score < 0.1
    assert [s.chunk.page for s in stream.sources] == [7]


def test_hybrid_scores_are_cosine_not_fusion_scores() -> None:
    svc, store, _ = make_hybrid([9])
    question = "which benchmarks are used in training"
    stream = svc.ask(question)
    (expected,) = store.score_chunks(EMB.embed_query(question), [stored(store, 9)])
    assert stream.retrieved[1].score == pytest.approx(expected.score)


def test_hybrid_keeps_the_best_cosine_so_the_gate_matches_vector_mode() -> None:
    # The keyword index ranks pages 9 and 3 above page 7, the best cosine. However RRF
    # orders them, the gate must see page 7: hybrid may not refuse what vector answers.
    vector, _, _ = make(top_k=1, threshold=0.3)
    hybrid, _, _ = make_hybrid([9, 3], top_k=1, candidates=3, threshold=0.3)
    question = "which benchmarks are used in training"
    assert [r.chunk.page for r in hybrid.ask(question).retrieved] == [7]
    assert hybrid.ask(question).answer.status is vector.ask(question).answer.status


def test_hybrid_keeps_top_k_of_the_fused_ranking() -> None:
    svc, _, _ = make_hybrid([9, 3], top_k=2, candidates=3)
    stream = svc.ask("which benchmarks are used in training")
    assert len(stream.retrieved) == 2


def test_hybrid_passes_the_resolved_doc_filter_and_candidate_count() -> None:
    svc, store, keyword = make_hybrid([9], candidates=5)
    seed_doc(store, DOC_B, {1: "benchmarks in the other paper"})
    stream = svc.ask("benchmarks", doc_id=DOC_B[:8])
    assert keyword.calls == [("benchmarks", 5, DOC_B)]
    assert {r.chunk.doc_id for r in stream.retrieved} == {DOC_B}


def test_hybrid_skips_a_keyword_hit_missing_from_the_store() -> None:
    # The keyword index can lag the store; a chunk it returns that the store no longer
    # holds is dropped rather than shown without a score.
    svc, store, keyword = make_hybrid([])
    keyword.ranking = [stored(store, 9).model_copy(update={"doc_id": DOC_B})]
    stream = svc.ask("which benchmarks are used in training")
    assert [r.chunk.page for r in stream.retrieved] == [7]


def test_hybrid_with_an_empty_store_is_not_found_with_no_documents() -> None:
    svc, _, _ = make(seed=False, threshold=0.1, keyword=ScriptedKeywordIndex())
    assert svc.ask("anything").answer.reason is NotFoundReason.NO_DOCUMENTS
