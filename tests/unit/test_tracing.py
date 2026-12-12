"""Answering is traced step by step, and the trace id reaches the answer and the logs."""

import json
import logging

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from intelliquery.answering.service import AnswerService
from intelliquery.api.app import TRACE_ID_HEADER, create_app
from intelliquery.config import Settings
from intelliquery.logging import JsonFormatter
from intelliquery.tracing import configure_tracing, step
from tests.unit.test_answering import COLLECTION, SESSION, ScriptedChat, ScriptedRetriever, verdicts
from tests.unit.test_api import UNREACHABLE_DB


@pytest.fixture(scope="module")
def exporter() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    configure_tracing("test", environment="test", processor=SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
def spans(exporter: InMemorySpanExporter) -> InMemorySpanExporter:
    exporter.clear()
    return exporter


def by_name(finished: tuple[ReadableSpan, ...]) -> dict[str, ReadableSpan]:
    return {span.name: span for span in finished}


async def test_each_answering_step_is_a_span_with_token_counts(
    spans: InMemorySpanExporter,
) -> None:
    chat = ScriptedChat("Standalone question?", "The limit is 8 C [1].", verdicts(True))
    service = AnswerService(ScriptedRetriever(), chat)

    answer = await service.answer(SESSION, COLLECTION, "And the limit?", [("user", "Hi")])

    recorded = by_name(spans.get_finished_spans())
    assert set(recorded) == {"answer", "rewrite", "retrieve", "generate", "verify"}
    root = recorded["answer"]
    assert all(span.context.trace_id == root.context.trace_id for span in recorded.values())
    assert all(
        span.parent and span.parent.span_id == root.context.span_id
        for span in (
            recorded["rewrite"],
            recorded["retrieve"],
            recorded["generate"],
            recorded["verify"],
        )
    )
    generate = recorded["generate"].attributes or {}
    assert generate["gen_ai.request.model"] == "scripted"
    assert (generate["gen_ai.usage.input_tokens"], generate["gen_ai.usage.output_tokens"]) == (
        10,
        5,
    )
    assert (recorded["retrieve"].attributes or {})["intelliquery.chunks"] == 3
    assert (recorded["verify"].attributes or {})["intelliquery.supported"] == 1
    totals = root.attributes or {}
    assert (totals["gen_ai.usage.input_tokens"], totals["intelliquery.citations"]) == (30, 1)

    assert answer.trace_id == format(root.context.trace_id, "032x")
    assert set(answer.timings) == {"rewrite", "retrieve", "generate", "verify"}
    assert all(ms >= 0 for ms in answer.timings.values())


async def test_an_abstention_records_why_without_calling_the_model(
    spans: InMemorySpanExporter,
) -> None:
    chat = ScriptedChat()
    answer = await AnswerService(ScriptedRetriever([]), chat).answer(SESSION, COLLECTION, "q")

    recorded = by_name(spans.get_finished_spans())
    assert set(recorded) == {"answer", "retrieve"}
    assert (recorded["answer"].attributes or {})["intelliquery.abstained"] is True
    assert answer.abstained
    assert set(answer.timings) == {"retrieve"}


def test_step_records_failures_and_still_counts_the_time(spans: InMemorySpanExporter) -> None:
    timings: dict[str, int] = {}
    with pytest.raises(RuntimeError), step("embed_query", timings):
        raise RuntimeError("endpoint down")

    (span,) = spans.get_finished_spans()
    assert span.status.status_code.name == "ERROR"
    assert span.events[0].name == "exception"
    assert "embed_query" in timings


def test_log_lines_inside_a_span_carry_its_trace_id(spans: InMemorySpanExporter) -> None:
    record = logging.makeLogRecord({"name": "t", "levelname": "INFO", "msg": "hello"})
    assert "trace_id" not in json.loads(JsonFormatter().format(record))

    with step("answer") as span:
        payload = json.loads(JsonFormatter().format(record))

    assert payload["trace_id"] == format(span.get_span_context().trace_id, "032x")
    assert len(payload["span_id"]) == 16


def test_api_requests_are_traced_but_probes_are_not(spans: InMemorySpanExporter) -> None:
    settings = Settings(environment="test", database_url=UNREACHABLE_DB)
    with TestClient(create_app(settings)) as client:
        info = client.get("/api/info")
        probe = client.get("/healthz")

    (span,) = spans.get_finished_spans()
    assert span.name == "GET /api/info"
    assert (span.attributes or {})["http.response.status_code"] == 200
    assert info.headers[TRACE_ID_HEADER] == format(span.context.trace_id, "032x")
    assert TRACE_ID_HEADER not in probe.headers
