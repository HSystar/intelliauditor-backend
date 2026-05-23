"""
app/main.py — IntelliAuditor FastAPI application.
"""
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.middleware.request_context import RequestContextMiddleware

_start_time = time.monotonic()
log = get_logger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(debug=settings.DEBUG)
    log.info("app.startup", version=settings.APP_VERSION,
             env=settings.APP_ENV, mock_ocr=settings.mock_ocr)
    yield
    log.info("app.shutdown")

def create_app() -> FastAPI:
    app = FastAPI(
        title="IntelliAuditor API",
        description="""
# IntelliAuditor — AI-powered Utility Bill Analysis

Upload a K-Electric bill and get back structured JSON with:

- **All 28 extracted fields** — consumer number, billing month, tariff category, units, PF, MDI, FAC, total...
- **NEPRA validation** — PF threshold check, MDI vs contract, FAC range, total cross-check
- **Extraction quality** — how many fields were found and at what OCR confidence
- **Warnings & errors** — actionable issues (PF penalty, MDI overrun, etc.)

## Quick Start

1. `POST /api/v1/pipeline/analyze` — upload a bill and get instant results
2. Try the **Swagger UI below** — use the "Try it out" button on `/analyze`

## Authentication

Set `Authorization: Bearer <token>` for production. Development endpoints are open.
        """,
        version=settings.APP_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Middleware
    app.add_middleware(CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET","POST","PUT","PATCH","DELETE","OPTIONS"],
        allow_headers=["*"])
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(RequestContextMiddleware)

    # Routers
    from app.api.v1.pipeline import router as pipeline_router
    app.include_router(pipeline_router, prefix="/api/v1")

    # Root health
    @app.get("/health", tags=["Health"], summary="Liveness probe")
    async def root_health():
        return {"status": "ok", "version": settings.APP_VERSION,
                "uptime_s": round(time.monotonic() - _start_time, 1)}

    @app.get("/", tags=["Root"])
    async def root():
        return {"service": "IntelliAuditor API", "version": settings.APP_VERSION,
                "docs": "/docs", "pipeline": "/api/v1/pipeline/analyze"}

    return app

app = create_app()
