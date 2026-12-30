"""FastAPI application."""

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from app.api import documents, health
from app.config import ALLOWED_HOSTS, ALLOWED_ORIGINS, UPLOAD_DIR, get_settings
from app.db import create_session_factory
from app.services.embedding import BgeEmbedder, Embedder
from app.services.ingestion import recover_interrupted
from app.services.storage import FileStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def create_app(
    database_url: str | None = None,
    embedder: Embedder | None = None,
    upload_dir: Path = UPLOAD_DIR,
) -> FastAPI:
    """Build the application. Arguments let tests substitute dependencies."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        sessions = create_session_factory(database_url or get_settings().database_url)
        app.state.sessions = sessions
        app.state.embedder = embedder or BgeEmbedder()
        app.state.store = FileStore(upload_dir)
        recovered = recover_interrupted(sessions)
        if recovered:
            logger.warning("Marked %d interrupted documents as failed", recovered)
        yield
        sessions.kw["bind"].dispose()

    app = FastAPI(title="Personal AI OS", lifespan=lifespan)

    @app.middleware("http")
    async def guard_and_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Block other websites from calling the API, and log each request."""
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        origin = request.headers.get("origin")
        own_origin = f"{request.url.scheme}://{request.url.netloc}"
        if origin and origin not in (*ALLOWED_ORIGINS, own_origin):
            response: Response = JSONResponse(
                {"detail": "Origin not allowed."}, status_code=403
            )
        else:
            response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s %s %d %.0fms",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_ORIGINS),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(ALLOWED_HOSTS))
    app.include_router(documents.router)
    app.include_router(health.router)
    return app


app = create_app()
