"""Index a dataset's corpus, ask every question, and score the results."""

import hashlib
import logging
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from intelliquery.answering.service import AnswerService
from intelliquery.db import models
from intelliquery.evaluation.corpus import MarkdownParser
from intelliquery.evaluation.dataset import Dataset
from intelliquery.evaluation.gates import GateResult, check_gates
from intelliquery.evaluation.metrics import (
    CaseResult,
    aggregate,
    describe,
    score_answer,
    score_retrieval,
)
from intelliquery.identity import get_local_user
from intelliquery.ingestion.pipeline import IngestionPipeline
from intelliquery.ingestion.service import source_key
from intelliquery.providers import Embedder
from intelliquery.retrieval import Retriever
from intelliquery.storage import LocalStorage

logger = logging.getLogger(__name__)

Factory = async_sessionmaker[AsyncSession]


@dataclass
class EvalReport:
    dataset: str
    mode: str
    config: dict[str, Any]
    results: list[CaseResult]
    metrics: dict[str, float]
    gates: list[GateResult] = field(default_factory=list)
    git_sha: str | None = None
    run_id: uuid.UUID | None = None

    @property
    def passed(self) -> bool:
        return all(gate.passed for gate in self.gates)


def collection_name(dataset: Dataset) -> str:
    return f"eval: {dataset.name}"


async def _drop_collection(factory: Factory, owner_id: uuid.UUID, name: str) -> None:
    async with factory() as session, session.begin():
        await session.execute(
            delete(models.Collection).where(
                models.Collection.owner_id == owner_id, models.Collection.name == name
            )
        )


async def _index(
    factory: Factory,
    dataset: Dataset,
    owner_id: uuid.UUID,
    embedder: Embedder,
    storage_dir: Path,
    max_tokens: int,
) -> uuid.UUID:
    """Create a fresh collection holding the corpus and return its id."""
    storage = LocalStorage(storage_dir)
    # A run that was killed may have left its collection behind.
    await _drop_collection(factory, owner_id, collection_name(dataset))

    async with factory() as session, session.begin():
        collection = models.Collection(owner_id=owner_id, name=collection_name(dataset))
        session.add(collection)
        await session.flush()
        collection_id = collection.id
        document_ids = []
        for document in dataset.documents:
            document_id = uuid.uuid4()
            await storage.put(source_key(document_id), document.content)
            session.add(
                models.Document(
                    id=document_id,
                    collection_id=collection_id,
                    filename=document.filename,
                    content_type="text/markdown",
                    sha256=hashlib.sha256(document.content).hexdigest(),
                    size_bytes=len(document.content),
                    storage_key=source_key(document_id),
                )
            )
            document_ids.append(document_id)

    pipeline = IngestionPipeline(
        parser=MarkdownParser(), embedder=embedder, storage=storage, max_chunk_tokens=max_tokens
    )
    for document_id in document_ids:
        await pipeline.run(factory, document_id)
    return collection_id


async def _run_case(
    factory: Factory,
    collection_id: uuid.UUID,
    result: CaseResult,
    retriever: Retriever,
    answer_service: AnswerService | None,
) -> None:
    case = result.case
    async with factory() as session, session.begin():
        chunks = await retriever.retrieve(session, collection_id, case.question)
    result.retrieved = [describe(c) for c in chunks]
    if case.answerable:
        result.retrieval = score_retrieval(case, chunks)

    if answer_service is None:
        return
    async with factory() as session, session.begin():
        answer = await answer_service.answer(session, collection_id, case.question)
    cited = [citation.chunk for citation in answer.citations]
    result.answer_text = answer.text
    result.cited = [describe(c) for c in cited]
    result.answer = score_answer(
        case, answer.text, cited, abstained=answer.abstained, verified=answer.verified
    )
    result.latency_ms = answer.latency_ms
    result.input_tokens, result.output_tokens = answer.input_tokens, answer.output_tokens


async def evaluate(
    factory: Factory,
    dataset: Dataset,
    *,
    embedder: Embedder,
    retriever: Retriever,
    answer_service: AnswerService | None = None,
    mode: str,
    gates: dict[str, float],
    config: dict[str, Any] | None = None,
    git_sha: str | None = None,
    max_chunk_tokens: int = 350,
) -> EvalReport:
    """Run every case, record the run in `eval_runs`, and return the report.

    The corpus is indexed into a collection of its own that is deleted afterwards, so
    each run starts from the same state and nothing is left for the UI to show.
    `retriever` must search with `embedder`, the one the corpus is indexed with.
    """
    results = [CaseResult(case) for case in dataset.cases]
    async with factory() as session, session.begin():
        owner_id = (await get_local_user(session)).id
    with tempfile.TemporaryDirectory(prefix="intelliquery-eval-") as storage_dir:
        try:
            collection_id = await _index(
                factory, dataset, owner_id, embedder, Path(storage_dir), max_chunk_tokens
            )
            for result in results:
                await _run_case(factory, collection_id, result, retriever, answer_service)
                logger.info(
                    "evaluated case",
                    extra={"case": result.case.id, "problems": result.problems},
                )
        finally:
            await _drop_collection(factory, owner_id, collection_name(dataset))

    metrics = aggregate(results)
    report = EvalReport(
        dataset=dataset.name,
        mode=mode,
        config={"cases": len(results), **(config or {})},
        results=results,
        metrics=metrics,
        gates=check_gates(gates, metrics),
        git_sha=git_sha,
    )
    async with factory() as session, session.begin():
        run = models.EvalRun(
            dataset=dataset.name,
            git_sha=git_sha,
            config={"mode": mode, **report.config},
            metrics={**metrics, "gates_passed": report.passed},
        )
        session.add(run)
        await session.flush()
        report.run_id = run.id
    return report
