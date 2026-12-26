"""FastAPI REST routes for FinBase Customer Support Assistant."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Query, Request

from app.schemas.chat_schema import (
    ChatRequest,
    ChatResponse,
    DocumentSummary,
    HealthResponse,
    IngestResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["FinBase RAG API"])

EVAL_SUMMARY_PATH = Path(__file__).resolve().parent.parent / "evaluation" / "eval_results.json"


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    pipeline = request.app.state.pipeline
    return HealthResponse(
        status="healthy",
        indexed_chunks=pipeline.vector_store.count(),
        documents_indexed=len(pipeline.vector_store.get_indexed_hashes()),
        embedding_model=pipeline.settings.embedding_model,
        llm_mode=pipeline.llm_service.active_mode,
        hybrid_search=pipeline.settings.enable_hybrid_search,
        deduplication=pipeline.settings.enable_deduplication,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    """Answer a customer financial question grounded strictly in the FinBase PDFs."""
    pipeline = request.app.state.pipeline
    try:
        return pipeline.answer_question(payload)
    except FileNotFoundError as exc:
        logger.error("Knowledge-base file missing: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Error processing chat query")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your question. Please try again.",
        ) from exc


@router.delete("/chat/{conversation_id}")
def reset_conversation(conversation_id: str, request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.pipeline
    cleared = pipeline.memory.clear(conversation_id)
    return {"conversation_id": conversation_id, "cleared": cleared}


@router.get("/documents", response_model=List[DocumentSummary])
def list_documents(request: Request) -> List[DocumentSummary]:
    pipeline = request.app.state.pipeline
    return pipeline.get_document_summaries()


@router.post("/ingest", response_model=IngestResponse)
def trigger_ingest(
    request: Request,
    force_rebuild: bool = Query(default=False, description="Rebuild index from scratch"),
) -> IngestResponse:
    pipeline = request.app.state.pipeline
    try:
        return pipeline.ingest_documents(force_rebuild=force_rebuild)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Document ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@router.get("/evaluation")
def get_evaluation_results() -> Dict[str, Any]:
    """Return latest measured RAG evaluation & ablation experiment results."""
    if not EVAL_SUMMARY_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation results have not been generated yet. Run python -m app.evaluation.evaluate",
        )
    with EVAL_SUMMARY_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@router.get("/source/{filename}/{page}")
def get_source_page_chunks(filename: str, page: int, request: Request) -> Dict[str, Any]:
    """Inspect indexed chunks for a specific PDF filename and page number."""
    if not filename.endswith(".pdf") or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid PDF filename.")
    if page < 1 or page > 200:
        raise HTTPException(status_code=400, detail="Invalid page number.")
    pipeline = request.app.state.pipeline
    chunks = pipeline.vector_store.get_chunks_by_source_page(filename, page)
    if not chunks:
        raise HTTPException(status_code=404, detail=f"No indexed content found for {filename} page {page}.")
    return {"document": filename, "page": page, "chunks": chunks}
