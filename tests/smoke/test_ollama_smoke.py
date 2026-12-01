"""Real-model smoke tests (Task 6): the full ask path against local Ollama."""

from pathlib import Path

import pytest

from rag.bootstrap import Container, build
from rag.core.models import AnswerStatus
from tests.helpers import isolated_settings, make_pdf

pytestmark = pytest.mark.ollama

PAGES = [
    "Introduction. We propose a contrastive pretraining method for image classifiers.",
    "Experiments. We evaluate on three benchmarks: ImageNet, CIFAR-100 and COCO. "
    "The proposed method improves top-1 accuracy by 4.2% over the baseline.",
    "Limitations. Training takes 12 hours on 8 GPUs. Results are sensitive to label noise.",
]


@pytest.fixture(scope="module")
def container(tmp_path_factory: pytest.TempPathFactory) -> Container:
    path: Path = tmp_path_factory.mktemp("smoke") / "chroma"
    c = build(isolated_settings(chroma_path=path, adapters="real"))
    c.ingest.ingest(make_pdf(PAGES), "paper.pdf")
    return c


def test_in_scope_question_is_answered_with_valid_citation(container: Container) -> None:
    stream = container.ask.ask("Which benchmarks are used for evaluation?")
    text = "".join(stream)
    answer = stream.answer
    assert answer.status is AnswerStatus.ANSWERED, text
    assert 2 in {c.page for c in answer.citations}


def test_out_of_scope_question_is_not_found(container: Container) -> None:
    stream = container.ask.ask("What is the capital of Peru?")
    text = "".join(stream)
    assert stream.answer.status is AnswerStatus.NOT_FOUND, text
