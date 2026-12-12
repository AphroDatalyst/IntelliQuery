"""Tracing with OpenTelemetry.

Every request and every step of answering a question (rewrite, each search, rerank,
generation, verification) is a span, with model names and token counts as attributes.
Spans are always created, so each answer has a trace id that is stored with it and
written to the logs. They are exported only when an OTLP endpoint is configured.
"""

import logging
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span
from opentelemetry.util.types import AttributeValue

from intelliquery import __version__

logger = logging.getLogger(__name__)

_provider: TracerProvider | None = None

Timings = dict[str, int]
"""Milliseconds spent per step, keyed by step name."""


def configure_tracing(
    service_name: str,
    *,
    environment: str,
    otlp_endpoint: str | None = None,
    processor: SpanProcessor | None = None,
) -> TracerProvider:
    """Install the process-wide tracer provider. Later calls return the first one.

    `otlp_endpoint` is the collector's base URL, for example http://localhost:4318.
    `processor` adds a span processor; tests use it to capture spans in memory.
    """
    global _provider
    if _provider is None:
        _provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": service_name,
                    "service.version": __version__,
                    "deployment.environment.name": environment,
                }
            )
        )
        if otlp_endpoint:
            # Deferred: the exporter pulls in protobuf, which nothing else needs.
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            exporter = OTLPSpanExporter(endpoint=otlp_endpoint.rstrip("/") + "/v1/traces")
            _provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info("exporting traces", extra={"otlp_endpoint": otlp_endpoint})
        trace.set_tracer_provider(_provider)
    if processor is not None:
        _provider.add_span_processor(processor)
    return _provider


def shutdown_tracing() -> None:
    """Flush spans that are waiting to be exported."""
    if _provider is not None:
        _provider.force_flush()


tracer = trace.get_tracer("intelliquery")


@contextmanager
def step(
    name: str,
    timings: Timings | None = None,
    *,
    attributes: Mapping[str, AttributeValue] | None = None,
) -> Iterator[Span]:
    """Run a block as a span, adding its duration to `timings` under `name`."""
    started = time.perf_counter()
    with tracer.start_as_current_span(name, attributes=attributes) as span:
        try:
            yield span
        finally:
            if timings is not None:
                elapsed = round((time.perf_counter() - started) * 1000)
                timings[name] = timings.get(name, 0) + elapsed


def current_trace_id() -> str | None:
    """The current trace id as 32 hex digits, or None outside a trace."""
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


def record_usage(
    span: Span, model: str, input_tokens: int | None, output_tokens: int | None
) -> None:
    """Attach model and token counts to a span (OpenTelemetry GenAI attribute names)."""
    span.set_attribute("gen_ai.request.model", model)
    if input_tokens is not None:
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
    if output_tokens is not None:
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
