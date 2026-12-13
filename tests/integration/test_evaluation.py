"""`intelliquery eval` end to end: index the bundled corpus, score it, gate it, clean up."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from intelliquery.answering.service import AnswerService
from intelliquery.db import models
from intelliquery.db.base import Base
from intelliquery.evaluation.dataset import load_dataset
from intelliquery.evaluation.gates import load_gates
from intelliquery.evaluation.lexical import LexicalEmbedder
from intelliquery.evaluation.runner import evaluate
from intelliquery.providers import ChatMessage, ChatResult
from intelliquery.retrieval.search import HybridRetriever

pytestmark = pytest.mark.integration

Factory = async_sessionmaker[AsyncSession]
HANDBOOK = Path(__file__).resolve().parents[2] / "evals" / "handbook"


class CitesFirstSource:
    """A chat model that answers every question from the top-ranked source."""

    model = "cites-first"

    async def complete(
        self, messages: Sequence[ChatMessage], *, max_tokens: int, json_output: bool = False
    ) -> ChatResult:
        return ChatResult("The documents cover this [1].", input_tokens=7, output_tokens=3)


async def count(factory: Factory, model: type[Base]) -> int:
    async with factory() as session:
        return await session.scalar(select(func.count()).select_from(model)) or 0


async def test_offline_run_meets_its_gates_and_leaves_only_the_run_record(
    session_factory: Factory,
) -> None:
    dataset = load_dataset(HANDBOOK)
    embedder = LexicalEmbedder()

    report = await evaluate(
        session_factory,
        dataset,
        embedder=embedder,
        retriever=HybridRetriever(embedder),
        mode="offline",
        gates=load_gates(HANDBOOK / "gates.toml", "offline"),
        git_sha="abc123",
    )

    failed = [(g.metric, g.actual) for g in report.gates if not g.passed]
    assert not failed, failed
    assert report.gates
    assert len(report.results) == len(dataset.cases)
    assert not any(key.startswith("answering.") for key in report.metrics)
    # The corpus collection is gone; the run is recorded against its commit.
    assert await count(session_factory, models.Collection) == 0
    assert await count(session_factory, models.Chunk) == 0
    async with session_factory() as session:
        run = await session.get(models.EvalRun, report.run_id)
    assert run is not None
    assert (run.dataset, run.git_sha, run.config["mode"]) == ("handbook", "abc123", "offline")
    assert run.metrics["gates_passed"] is True
    assert run.metrics["retrieval.mrr"] == report.metrics["retrieval.mrr"]


async def test_answering_run_scores_answers_and_fails_gates_it_misses(
    session_factory: Factory,
) -> None:
    dataset = load_dataset(HANDBOOK)
    embedder = LexicalEmbedder()
    retriever = HybridRetriever(embedder)

    report = await evaluate(
        session_factory,
        dataset,
        embedder=embedder,
        retriever=retriever,
        answer_service=AnswerService(retriever, CitesFirstSource(), verify=False),
        mode="models",
        gates={"answering.answer_rate": 0.9, "answering.correct_abstention": 0.5},
    )

    metrics = report.metrics
    # It answers everything, so it never declines what the documents cannot answer.
    assert metrics["answering.answer_rate"] == 1.0
    assert metrics["answering.correct_abstention"] == 0.0
    # Its one citation is the top result, so precision follows retrieval at rank 1.
    assert metrics["answering.citation_precision"] == metrics["retrieval.hit_rate@1"]
    assert metrics["tokens.input"] == 7 * len(dataset.cases)
    assert not report.passed
    assert [g.metric for g in report.gates if not g.passed] == ["answering.correct_abstention"]
    declined = [r for r in report.results if not r.case.answerable]
    assert all("answered a question the documents cannot answer" in r.problems for r in declined)
