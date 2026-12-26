"""FastAPI application entrypoint for the FinBase AI Customer Support Assistant."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.routes.chat import router as chat_router
from app.services.rag_pipeline import RAGPipeline

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize RAG pipeline and auto-build vector store if empty on startup."""
    logger.info("Starting FinBase Customer Support Assistant API...")
    pipeline = RAGPipeline(settings)
    pipeline.ensure_indexed()
    app.state.pipeline = pipeline
    logger.info("API ready (llm_mode=%s, chunks=%d)", pipeline.llm_service.active_mode, pipeline.vector_store.count())
    yield
    logger.info("Shutting down FinBase API.")


app = FastAPI(
    title="FinBase AI Customer Support Assistant",
    description=(
        "Grounded Retrieval-Augmented Generation (RAG) API over six official FinBase "
        "financial knowledge-base PDFs with hybrid search (ChromaDB + BM25 RRF), "
        "near-duplicate deduplication, source citations, and hallucination safeguards."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    messages = [err.get("msg", "Invalid input") for err in exc.errors()]
    return JSONResponse(
        status_code=422,
        content={
            "detail": "; ".join(messages),
            "error_type": "validation_error",
        },
    )


@app.get("/", tags=["Root"])
def root():
    return {
        "message": "FinBase AI Customer Support Assistant API is running",
        "docs_url": "/docs",
        "health_url": "/api/health",
    }


app.include_router(chat_router)
