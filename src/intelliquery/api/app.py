"""FastAPI application factory."""

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from opentelemetry import trace

from intelliquery import __version__
from intelliquery.api.routes import collections, conversations, health
from intelliquery.config import Settings, get_settings
from intelliquery.db.session import create_engine, create_session_factory
from intelliquery.logging import configure_logging, request_id_var
from intelliquery.storage import LocalStorage
from intelliquery.tracing import configure_tracing, shutdown_tracing

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
TRACE_ID_HEADER = "X-Trace-ID"


def _not_api(scope: MutableMapping[str, Any]) -> bool:
    return not str(scope.get("path", "")).startswith("/api/")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_output=settings.log_json)
    configure_tracing(
        "intelliquery-api", environment=settings.environment, otlp_endpoint=settings.otlp_endpoint
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(settings)
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        logger.info("started", extra={"environment": settings.environment})
        try:
            yield
        finally:
            for model_client in app.state.model_clients:
                await model_client.aclose()
            await engine.dispose()
            shutdown_tracing()

    app = FastAPI(
        title="IntelliQuery",
        version=__version__,
        lifespan=lifespan,
        # Interactive docs are a development aid, not part of the production surface.
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None,
        # FastAPI records a server span per request. Only API calls are traced: health
        # probes and static files would only add noise. Step-level detail comes from
        # the answering pipeline's own spans, so per-dependency spans are off.
        telemetry={
            "exclude": _not_api,
            "operation_spans": False,
            "metrics": False,
            "logs": False,
        },
    )
    app.state.settings = settings
    app.state.storage = LocalStorage(settings.storage_dir)
    # Built on the first question, so the API can start without a chat model.
    app.state.answer_service = None
    app.state.model_clients = []

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            logger.info(
                "request",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
        finally:
            request_id_var.reset(token)
        response.headers[REQUEST_ID_HEADER] = request_id
        # The server span is FastAPI's own; expose its id so a caller can find the trace.
        span = trace.get_current_span()
        if span.get_span_context().is_valid:
            span.set_attribute("request.id", request_id)
            response.headers[TRACE_ID_HEADER] = format(span.get_span_context().trace_id, "032x")
        return response

    app.include_router(health.router)
    app.include_router(collections.router)
    app.include_router(conversations.router)

    # The built web UI, when present. Mounted last so API routes take precedence.
    if settings.web_dir and (settings.web_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
    return app
