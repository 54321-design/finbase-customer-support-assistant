"""Pydantic schemas for API requests, responses, citations, and telemetry."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Customer question payload for POST /api/chat."""

    question: str = Field(..., min_length=1, max_length=1000, description="Customer support question")
    conversation_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional session identifier for follow-up question memory",
    )
    category_filter: Optional[str] = Field(
        default=None,
        description="Optional explicit document category filter",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=10,
        description="Override default number of retrieved chunks",
    )

    @field_validator("question")
    @classmethod
    def strip_and_validate(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty or whitespace only.")
        return cleaned


class SourceCitation(BaseModel):
    """Traceable citation built strictly from actual retrieved chunk metadata."""

    document: str
    document_title: str
    document_code: str
    effective_date: str
    category: str
    section: str
    page: int
    clause_id: Optional[str] = None
    chunk_type: str = "policy"
    snippet: str
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    retrieval_method: str = "hybrid_rrf"


class RetrievalDebugInfo(BaseModel):
    """Optional observability metadata exposed for demo/debugging."""

    standalone_query: str
    detected_categories: List[str]
    best_dense_similarity: float
    chunks_retrieved: int
    chunks_after_threshold: int
    hybrid_enabled: bool
    latency_ms: float
    cache_hit: bool = False
    prompt_injection_flagged: bool = False


class ChatResponse(BaseModel):
    """Structured response returned by POST /api/chat."""

    answer: str
    sources: List[SourceCitation]
    grounded: bool
    abstained: bool = False
    confidence: str = Field(..., description="high | medium | low | none")
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    conversation_id: str
    generation_mode: str = Field(..., description="gemini | openai_compatible | extractive_fallback | safeguard_abstention")
    numerical_warnings: List[str] = Field(default_factory=list)
    debug: Optional[RetrievalDebugInfo] = None


class DocumentSummary(BaseModel):
    filename: str
    title: str
    short_name: str
    category: str
    document_code: str
    effective_date: str
    authority: str
    indexed_chunks: int
    pages: int


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    documents_indexed: int
    embedding_model: str
    llm_mode: str
    hybrid_search: bool
    deduplication: bool


class IngestResponse(BaseModel):
    status: str
    documents_processed: int
    documents_skipped_unchanged: int
    total_chunks: int
    duplicates_removed: int
    duration_seconds: float
