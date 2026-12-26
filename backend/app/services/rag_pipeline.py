"""End-to-end FinBase RAG pipeline orchestrator."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import DOCUMENT_REGISTRY, Settings
from app.schemas.chat_schema import (
    ChatRequest,
    ChatResponse,
    DocumentSummary,
    IngestResponse,
    RetrievalDebugInfo,
    SourceCitation,
)
from app.services.chunking import chunk_records
from app.services.document_loader import load_all_pdfs
from app.services.embeddings import EmbeddingService, get_embedding_service
from app.services.llm_service import (
    LLMService,
    build_abstention_message,
    check_unsupported_product_topic,
    detect_prompt_injection,
)
from app.services.memory import ConversationMemory
from app.services.preprocessing import parse_document_sections
from app.services.retriever import HybridRetriever
from app.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class QueryCache:
    """Simple bounded LRU cache for repeated single-turn queries."""

    def __init__(self, max_size: int = 128) -> None:
        self._cache: OrderedDict[str, ChatResponse] = OrderedDict()
        self._max_size = max_size
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[ChatResponse]:
        with self._lock:
            if key not in self._cache:
                return None
            self._cache.move_to_end(key)
            return self._cache[key].model_copy(deep=True)

    def put(self, key: str, value: ChatResponse) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value.model_copy(deep=True)
            if len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


class RAGPipeline:
    """Coordinates document ingestion, hybrid retrieval, safeguards, memory, and citations."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedding_service: EmbeddingService = get_embedding_service(settings.embedding_model)
        self.vector_store = ChromaVectorStore(
            persist_dir=settings.resolved_vector_db_path,
            collection_name=settings.collection_name,
            embedding_service=self.embedding_service,
        )
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            enable_hybrid=settings.enable_hybrid_search,
            enable_metadata_routing=settings.enable_metadata_routing,
            similarity_threshold=settings.similarity_threshold,
        )
        self.llm_service = LLMService(settings)
        self.memory = ConversationMemory()
        self.cache = QueryCache(max_size=128)
        self._page_counts: Dict[str, int] = {}

    def ingest_documents(self, force_rebuild: bool = False) -> IngestResponse:
        """Ingest all FinBase PDFs incrementally using SHA-256 content hashes."""
        start = time.perf_counter()
        loaded_docs = load_all_pdfs(self.settings.resolved_data_dir)

        if force_rebuild:
            self.vector_store.reset_collection()
            existing_hashes: Dict[str, str] = {}
        else:
            existing_hashes = self.vector_store.get_indexed_hashes()

        processed = 0
        skipped = 0
        total_dups_removed = 0

        for doc in loaded_docs:
            meta = doc["metadata"]
            filename = meta["source"]
            self._page_counts[filename] = meta.get("total_pages", 0)
            file_hash = meta["file_hash"]

            if not force_rebuild and existing_hashes.get(filename) == file_hash:
                skipped += 1
                logger.info("Skipping unchanged PDF: %s (hash=%s)", filename, file_hash[:10])
                continue

            # Replace old chunks if the PDF was modified
            if filename in existing_hashes:
                self.vector_store.delete_document(filename)

            records, dups_removed = parse_document_sections(
                doc, enable_deduplication=self.settings.enable_deduplication
            )
            total_dups_removed += dups_removed

            chunks = chunk_records(
                records,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            self.vector_store.upsert_chunks(chunks)
            processed += 1

        # Refresh BM25 index and clear query cache whenever the knowledge base changes
        if processed > 0 or force_rebuild or self.retriever._bm25 is None:
            self.retriever.rebuild_bm25_index()
            self.cache.clear()

        duration = round(time.perf_counter() - start, 2)
        total_chunks = self.vector_store.count()

        logger.info(
            "Ingestion complete: processed=%d skipped=%d total_chunks=%d dups_removed=%d time=%.2fs",
            processed,
            skipped,
            total_chunks,
            total_dups_removed,
            duration,
        )
        return IngestResponse(
            status="ok",
            documents_processed=processed,
            documents_skipped_unchanged=skipped,
            total_chunks=total_chunks,
            duplicates_removed=total_dups_removed,
            duration_seconds=duration,
        )

    def ensure_indexed(self) -> None:
        """Auto-build the index on startup if persistent ChromaDB is empty (e.g., fresh deploy)."""
        if self.vector_store.count() == 0:
            logger.info("Vector store is empty — running initial ingestion from %s", self.settings.resolved_data_dir)
            self.ingest_documents(force_rebuild=False)
        else:
            logger.info("Vector store ready with %d indexed chunks", self.vector_store.count())

    def get_document_summaries(self) -> List[DocumentSummary]:
        counts = self.vector_store.get_document_chunk_counts()
        summaries: List[DocumentSummary] = []
        for filename, reg in DOCUMENT_REGISTRY.items():
            pages = self._page_counts.get(filename, 0)
            if pages == 0:
                pdf_path = self.settings.resolved_data_dir / filename
                if pdf_path.exists():
                    try:
                        import pymupdf as fitz
                        with fitz.open(str(pdf_path)) as doc:
                            pages = len(doc)
                            self._page_counts[filename] = pages
                    except Exception:
                        pages = 0
            summaries.append(
                DocumentSummary(
                    filename=filename,
                    title=reg["title"],
                    short_name=reg["short_name"],
                    category=reg["category"],
                    document_code=reg["document_code"],
                    effective_date=reg["effective_date"],
                    authority=reg["authority"],
                    indexed_chunks=counts.get(filename, 0),
                    pages=pages,
                )
            )
        return summaries

    @staticmethod
    def _build_citations(chunks: List[Dict[str, Any]]) -> List[SourceCitation]:
        """Safeguard 3: Build citations strictly from actual retrieved chunk metadata."""
        citations: List[SourceCitation] = []
        for chunk in chunks:
            meta = chunk["metadata"]
            snippet = chunk["text"].strip()
            if len(snippet) > 420:
                snippet = snippet[:417].rstrip() + "..."
            citations.append(
                SourceCitation(
                    document=str(meta.get("source", "")),
                    document_title=str(meta.get("document_title", meta.get("source", ""))),
                    document_code=str(meta.get("document_code", "")),
                    effective_date=str(meta.get("effective_date", "2026-10-01")),
                    category=str(meta.get("category", "general")),
                    section=str(meta.get("section", "General")),
                    page=int(meta.get("page", 1)),
                    clause_id=meta.get("clause_id") or None,
                    chunk_type=str(meta.get("chunk_type", "policy")),
                    snippet=snippet,
                    relevance_score=float(chunk.get("relevance_score", 0.0)),
                    retrieval_method=str(chunk.get("retrieval_method", "hybrid_rrf")),
                )
            )
        return citations

    @staticmethod
    def _compute_confidence(best_dense: float, abstained: bool) -> tuple[str, float]:
        if abstained:
            return "none", round(min(best_dense, 0.3), 2)
        if best_dense >= 0.62:
            return "high", round(min(0.99, best_dense), 2)
        if best_dense >= 0.46:
            return "medium", round(best_dense, 2)
        return "low", round(best_dense, 2)

    def answer_question(self, request: ChatRequest) -> ChatResponse:
        t0 = time.perf_counter()
        conv_id = request.conversation_id or f"sess_{uuid.uuid4().hex[:10]}"
        top_k = request.top_k or self.settings.top_k

        # Safeguard 6: Prompt injection detection
        if detect_prompt_injection(request.question):
            latency = round((time.perf_counter() - t0) * 1000, 1)
            return ChatResponse(
                answer=build_abstention_message("prompt_injection"),
                sources=[],
                grounded=True,
                abstained=True,
                confidence="none",
                confidence_score=0.0,
                conversation_id=conv_id,
                generation_mode="safeguard_abstention",
                debug=RetrievalDebugInfo(
                    standalone_query=request.question,
                    detected_categories=[],
                    best_dense_similarity=0.0,
                    chunks_retrieved=0,
                    chunks_after_threshold=0,
                    hybrid_enabled=self.settings.enable_hybrid_search,
                    latency_ms=latency,
                    prompt_injection_flagged=True,
                ),
            )

        # Follow-up resolution via conversation memory (never used as factual source)
        has_history = bool(self.memory.get_history(conv_id))
        standalone_query = self.memory.rewrite_follow_up(request.question, conv_id)

        # Cache lookup only for standalone first-turn queries without custom overrides
        cache_key = f"{standalone_query.lower()}|{request.category_filter or ''}|{top_k}"
        if not has_history:
            cached = self.cache.get(cache_key)
            if cached is not None:
                cached.conversation_id = conv_id
                if cached.debug:
                    cached.debug.cache_hit = True
                    cached.debug.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                self.memory.add_turn(
                    conv_id,
                    request.question,
                    standalone_query,
                    cached.answer,
                    cached.debug.detected_categories if cached.debug else [],
                )
                return cached

        # Retrieve relevant chunks
        chunks, telemetry = self.retriever.retrieve(
            query=standalone_query,
            top_k=top_k,
            category_filter=request.category_filter,
            apply_threshold=True,
        )

        best_dense = float(telemetry["best_dense_similarity"])

        # Safeguard 1A: No chunks cleared relevance threshold -> abstain safely
        if not chunks:
            latency = round((time.perf_counter() - t0) * 1000, 1)
            resp = ChatResponse(
                answer=build_abstention_message("not_found"),
                sources=[],
                grounded=True,
                abstained=True,
                confidence="none",
                confidence_score=round(best_dense, 2),
                conversation_id=conv_id,
                generation_mode="safeguard_abstention",
                debug=RetrievalDebugInfo(
                    standalone_query=standalone_query,
                    latency_ms=latency,
                    **telemetry,
                ),
            )
            return resp

        # Safeguard 1B: Unsupported product/topic check (catches e.g. "30-year home loan")
        missing_topic = check_unsupported_product_topic(request.question, chunks)
        if missing_topic:
            latency = round((time.perf_counter() - t0) * 1000, 1)
            return ChatResponse(
                answer=build_abstention_message("not_found", missing_topic=missing_topic),
                sources=[],
                grounded=True,
                abstained=True,
                confidence="none",
                confidence_score=round(best_dense, 2),
                conversation_id=conv_id,
                generation_mode="safeguard_abstention",
                debug=RetrievalDebugInfo(
                    standalone_query=standalone_query,
                    latency_ms=latency,
                    **telemetry,
                ),
            )

        # Grounded generation (Gemini / OpenAI-compatible / Extractive fallback)
        answer_text, gen_mode, abstained, num_warnings = self.llm_service.generate(
            question=request.question,
            standalone_query=standalone_query,
            chunks=chunks,
        )

        citations = [] if abstained else self._build_citations(chunks)
        conf_label, conf_score = self._compute_confidence(best_dense, abstained)
        latency = round((time.perf_counter() - t0) * 1000, 1)

        response = ChatResponse(
            answer=answer_text,
            sources=citations,
            grounded=True,
            abstained=abstained,
            confidence=conf_label,
            confidence_score=conf_score,
            conversation_id=conv_id,
            generation_mode=gen_mode,
            numerical_warnings=num_warnings,
            debug=RetrievalDebugInfo(
                standalone_query=standalone_query,
                latency_ms=latency,
                **telemetry,
            ),
        )

        # Store conversation turn for follow-ups
        self.memory.add_turn(
            conv_id,
            request.question,
            standalone_query,
            answer_text,
            telemetry["detected_categories"],
        )
        if not has_history and not abstained:
            self.cache.put(cache_key, response)

        logger.info(
            "Chat query handled | conv=%s | mode=%s | abstained=%s | best_sim=%.3f | latency=%.1fms",
            conv_id,
            gen_mode,
            abstained,
            best_dense,
            latency,
        )
        return response
