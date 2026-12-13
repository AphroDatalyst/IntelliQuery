"""Command-line entry point: `intelliquery ingest`, `worker`, `status`, `ask`, `eval`."""

import argparse
import asyncio
import os
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from intelliquery.config import Settings, get_settings
from intelliquery.db import models
from intelliquery.db.session import create_engine, create_session_factory
from intelliquery.identity import get_local_user
from intelliquery.ingestion.service import UploadRejected, register_document
from intelliquery.logging import configure_logging
from intelliquery.storage import LocalStorage


async def get_or_create_collection(session: AsyncSession, name: str) -> models.Collection:
    user = await get_local_user(session)
    collection = await session.scalar(
        select(models.Collection).where(
            models.Collection.owner_id == user.id, models.Collection.name == name
        )
    )
    if collection is None:
        collection = models.Collection(owner_id=user.id, name=name)
        session.add(collection)
        await session.flush()
    return collection


async def _ingest(
    factory: async_sessionmaker[AsyncSession], settings: Settings, args: argparse.Namespace
) -> int:
    storage = LocalStorage(settings.storage_dir)
    failures = 0
    for path in args.paths:
        async with factory() as session, session.begin():
            collection = await get_or_create_collection(session, args.collection)
            try:
                document, created = await register_document(
                    session,
                    storage,
                    collection_id=collection.id,
                    filename=path.name,
                    data=path.read_bytes(),
                    max_bytes=settings.ingest_max_upload_mb * 1024 * 1024,
                )
            except (UploadRejected, OSError) as exc:
                failures += 1
                print(f"rejected  {path.name}: {exc}", file=sys.stderr)
                continue
            state = "queued" if created else f"already present ({document.status.value})"
            print(f"{state:<28} {document.id}  {path.name}")
    return 1 if failures else 0


async def _status(factory: async_sessionmaker[AsyncSession]) -> int:
    async with factory() as session:
        chunk_counts = (
            select(models.Chunk.document_id, func.count().label("chunks"))
            .group_by(models.Chunk.document_id)
            .subquery()
        )
        rows = await session.execute(
            select(
                models.Document.filename,
                models.Document.status,
                models.Document.page_count,
                func.coalesce(chunk_counts.c.chunks, 0),
                models.Document.error,
            )
            .outerjoin(chunk_counts, chunk_counts.c.document_id == models.Document.id)
            .order_by(models.Document.created_at)
        )
        for filename, status, pages, chunks, error in rows:
            line = f"{status.value:<11} pages={pages or '-':<4} chunks={chunks:<5} {filename}"
            print(f"{line}  [{error}]" if error else line)
    return 0


async def _ask(
    factory: async_sessionmaker[AsyncSession], settings: Settings, args: argparse.Namespace
) -> int:
    from intelliquery.answering.conversations import load_history, record_turn
    from intelliquery.answering.service import ChatModelNotConfigured, build_answer_service

    try:
        service, clients = build_answer_service(settings)
    except ChatModelNotConfigured as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        async with factory() as session, session.begin():
            collection = await get_or_create_collection(session, args.collection)
            history = (
                await load_history(session, args.conversation, settings.answer_history_turns)
                if args.conversation
                else []
            )
            answer = await service.answer(session, collection.id, args.question, history)
            message = await record_turn(
                session,
                user_id=collection.owner_id,
                collection_id=collection.id,
                question=args.question,
                answer=answer,
                conversation_id=args.conversation,
            )
            conversation_id = message.conversation_id
    finally:
        for model_client in clients:
            await model_client.aclose()

    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for citation in answer.citations:
            chunk = citation.chunk
            page = f", page {chunk.page_number}" if chunk.page_number is not None else ""
            section = f" - {chunk.section_path}" if chunk.section_path else ""
            print(f"  [{citation.marker}] {chunk.filename}{page} ({chunk.modality.value}){section}")
    status = "abstained" if answer.abstained else ("verified" if answer.verified else "unverified")
    print(
        f"\n{status} | {answer.latency_ms} ms | dropped: {answer.dropped_sentences}"
        f" | conversation: {conversation_id}",
        file=sys.stderr,
    )
    return 0


async def _eval(
    factory: async_sessionmaker[AsyncSession], settings: Settings, args: argparse.Namespace
) -> int:
    from intelliquery.answering.service import (
        AnswerService,
        ChatModelNotConfigured,
        build_answer_service,
        build_retriever,
    )
    from intelliquery.evaluation.dataset import DatasetError, load_dataset
    from intelliquery.evaluation.gates import load_gates
    from intelliquery.evaluation.lexical import LexicalEmbedder
    from intelliquery.evaluation.report import to_markdown, write_report
    from intelliquery.evaluation.runner import evaluate
    from intelliquery.providers.openai_compat import OpenAICompatClient
    from intelliquery.retrieval.search import HybridRetriever

    mode = "offline" if args.offline else "models"
    try:
        dataset = load_dataset(args.dataset)
        gates = {} if args.no_gates else load_gates(args.dataset / "gates.toml", mode)
    except DatasetError as exc:
        print(f"invalid dataset: {exc}", file=sys.stderr)
        return 2

    clients: list[OpenAICompatClient] = []
    service: AnswerService | None = None
    config: dict[str, object] = {"top_k": settings.retrieval_top_k}
    if args.offline:
        # Deterministic and model-free: retrieval only, no reranker, no chat model.
        retriever = HybridRetriever(
            LexicalEmbedder(),
            candidates=settings.retrieval_candidates,
            top_k=settings.retrieval_top_k,
        )
    else:
        retriever, clients = build_retriever(settings)
        config["reranker"] = settings.rerank_model
        if not args.retrieval_only:
            try:
                service, chat_clients = build_answer_service(settings, retriever)
            except ChatModelNotConfigured as exc:
                print(f"{exc} Or pass --retrieval-only.", file=sys.stderr)
                return 2
            clients += chat_clients
            config |= {"chat_model": settings.chat_model, "verify": settings.answer_verify}
    config["embedding_model"] = retriever.embedder.model

    try:
        report = await evaluate(
            factory,
            dataset,
            embedder=retriever.embedder,
            retriever=retriever,
            answer_service=service,
            mode=mode,
            gates=gates,
            config=config,
            git_sha=args.git_sha,
            max_chunk_tokens=settings.ingest_max_chunk_tokens,
        )
    finally:
        for model_client in clients:
            await model_client.aclose()

    print(to_markdown(report))
    if args.report:
        json_path, markdown_path = write_report(report, args.report)
        print(f"report written to {json_path} and {markdown_path}", file=sys.stderr)
    return 0 if report.passed else 1


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level, json_output=settings.log_json)
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    try:
        if args.command == "ingest":
            return await _ingest(factory, settings, args)
        if args.command == "status":
            return await _status(factory)
        if args.command == "ask":
            return await _ask(factory, settings, args)
        if args.command == "eval":
            return await _eval(factory, settings, args)
        from intelliquery.worker import run_worker

        await run_worker(factory, settings, drain=args.drain)
        return 0
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="intelliquery")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="queue PDF files for ingestion")
    ingest.add_argument("paths", nargs="+", type=Path)
    ingest.add_argument("--collection", default="default")

    worker = commands.add_parser("worker", help="process queued ingestion jobs")
    worker.add_argument("--drain", action="store_true", help="exit when the queue is empty")

    ask = commands.add_parser("ask", help="answer a question from a collection, with citations")
    ask.add_argument("question")
    ask.add_argument("--collection", default="default")
    ask.add_argument("--conversation", type=uuid.UUID, help="continue an earlier conversation")

    commands.add_parser("status", help="list documents and their ingestion state")

    evaluate = commands.add_parser(
        "eval",
        help="score retrieval and answers on a dataset; exits 1 when a gate is missed",
    )
    evaluate.add_argument("dataset", type=Path, help="dataset directory, e.g. evals/handbook")
    mode = evaluate.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline",
        action="store_true",
        help="use a deterministic lexical embedder and no chat model (retrieval only)",
    )
    mode.add_argument(
        "--retrieval-only", action="store_true", help="use the configured embedder, skip answering"
    )
    evaluate.add_argument("--report", type=Path, help="directory to write report.json and .md")
    evaluate.add_argument("--no-gates", action="store_true", help="report scores, never fail")
    evaluate.add_argument(
        "--git-sha",
        default=os.environ.get("GITHUB_SHA"),
        help="commit to record the run against (default: $GITHUB_SHA)",
    )

    return asyncio.run(_run(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
