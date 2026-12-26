"""Section-aware, FAQ-aware, and table-aware document chunking with LangChain."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def chunk_records(
    records: List[Dict[str, Any]],
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> List[Dict[str, Any]]:
    """Split preprocessed section records into traceable, context-enriched chunks.

    - Short FAQ items and structured tables are kept intact so Q+A pairs and
      table headers/values are never severed.
    - Longer policy sections use LangChain's RecursiveCharacterTextSplitter with
      paragraph/sentence/word separators and overlap to preserve continuity.
    - Every chunk is prefixed with Document title + Section heading context for
      stronger semantic retrieval and unambiguous attribution.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        length_function=len,
    )

    chunks: List[Dict[str, Any]] = []
    for rec in records:
        meta = dict(rec["metadata"])
        raw_text = rec["text"].strip()
        if not raw_text:
            continue

        header_prefix = (
            f"[{meta.get('short_name', meta.get('source'))} | {meta.get('section', '')}]\n"
        )

        # Keep intact tables and concise FAQs as single cohesive chunks
        keep_intact = (
            rec["chunk_type"] in {"faq", "exclusion"} and len(raw_text) <= max(chunk_size * 2, 1200)
        ) or (rec["chunk_type"] == "table" and len(raw_text) <= max(chunk_size * 2, 1400))

        sub_texts = [raw_text] if keep_intact else splitter.split_text(raw_text)

        for idx, sub in enumerate(sub_texts):
            sub_clean = sub.strip()
            if len(sub_clean) < 20:
                continue

            enriched_text = f"{header_prefix}{sub_clean}" if not sub_clean.startswith("[") else sub_clean
            source = meta.get("source", "doc")
            page = meta.get("page", 1)
            clause = meta.get("clause_id", "")
            chunk_id = f"{source}_p{page}_{len(chunks):04d}"

            chunk_meta = {
                "source": str(source),
                "document_title": str(meta.get("title", source)),
                "short_name": str(meta.get("short_name", source)),
                "category": str(meta.get("category", "general")),
                "document_code": str(meta.get("document_code", "")),
                "effective_date": str(meta.get("effective_date", "2026-10-01")),
                "page": int(page),
                "section": str(meta.get("section", "General")),
                "chunk_type": str(rec.get("chunk_type", "policy")),
                "clause_id": str(clause),
                "file_hash": str(meta.get("file_hash", "")),
                "duplicate_count": int(meta.get("duplicate_count", 0)),
                "sub_chunk_index": int(idx),
                "total_sub_chunks": int(len(sub_texts)),
            }

            chunks.append(
                {
                    "id": chunk_id,
                    "text": enriched_text,
                    "raw_text": sub_clean,
                    "metadata": chunk_meta,
                }
            )

    logger.info(
        "Created %d chunks from %d records (chunk_size=%d, overlap=%d)",
        len(chunks),
        len(records),
        chunk_size,
        chunk_overlap,
    )
    return chunks
