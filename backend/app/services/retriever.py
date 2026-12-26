"""Hybrid Retriever combining Dense Vector Search (ChromaDB) + BM25 via RRF,
with soft metadata category routing and relevance threshold gating.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from app.config import DOCUMENT_REGISTRY
from app.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "for", "on", "with", "at", "by", "from", "as", "into", "about",
    "what", "when", "where", "which", "who", "how", "can", "could", "do",
    "does", "did", "i", "my", "me", "you", "your", "if", "it", "this", "that",
    "there", "any", "and", "or", "but", "not", "no", "will", "would", "get",
}


def tokenize(text: str) -> List[str]:
    """Domain-aware tokenizer that preserves codes like U69, T+2, 15G, 3.49%, ₹5,000."""
    text = text.lower()
    text = text.replace("₹", "rs ")
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?(?:\+[0-9]+)?%?", text)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def detect_query_categories(query: str) -> List[str]:
    """Soft-route a query to matching FinBase categories.

    Returns multiple categories for cross-document queries, or [] when ambiguous
    (never forces a brittle filter when unsure).
    """
    q = query.lower()
    scores: Dict[str, int] = {}

    for _filename, info in DOCUMENT_REGISTRY.items():
        cat = info["category"]
        hit_score = 0
        for kw in info.get("keywords", []):
            if kw in q:
                # Longer multi-word phrases carry higher routing confidence
                hit_score += 2 if " " in kw else 1
        if hit_score > 0:
            scores[cat] = hit_score

    if not scores:
        return []

    max_score = max(scores.values())
    # Return all categories within strong relevance (handles cross-document questions cleanly)
    return [cat for cat, s in sorted(scores.items(), key=lambda x: -x[1]) if s >= max(1, max_score - 1)]


class HybridRetriever:
    """Retrieves relevant FinBase policy chunks using:
    1. Soft metadata category routing (never drops cross-document hits)
    2. Dense vector search (all-MiniLM-L6-v2 + ChromaDB cosine similarity)
    3. Sparse lexical search (BM25Okapi for exact codes/figures like U69, 15H, 3.49%)
    4. Reciprocal Rank Fusion (RRF) + policy-section authority boost
    5. Relevance threshold gating (abstention safeguard against out-of-domain queries)
    """

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        enable_hybrid: bool = True,
        enable_metadata_routing: bool = True,
        similarity_threshold: float = 0.35,
    ) -> None:
        self.vector_store = vector_store
        self.enable_hybrid = enable_hybrid
        self.enable_metadata_routing = enable_metadata_routing
        self.similarity_threshold = similarity_threshold
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: List[Dict[str, Any]] = []
        self.rebuild_bm25_index()

    def rebuild_bm25_index(self) -> None:
        docs = self.vector_store.get_all_documents()
        self._bm25_docs = docs
        if not docs:
            self._bm25 = None
            return
        corpus = [tokenize(d["text"]) for d in docs]
        self._bm25 = BM25Okapi(corpus)
        logger.info("Built BM25 index over %d chunks", len(docs))

    def _bm25_search(
        self,
        query: str,
        top_k: int = 12,
        category_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not self._bm25 or not self._bm25_docs:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        hits: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            raw_score = float(scores[idx])
            if raw_score <= 0:
                break
            doc = self._bm25_docs[idx]
            if category_filter and doc["metadata"].get("category") != category_filter:
                continue
            hits.append(
                {
                    "id": doc["id"],
                    "text": doc["text"],
                    "metadata": doc["metadata"],
                    "bm25_score": raw_score,
                }
            )
            if len(hits) >= top_k:
                break
        return hits

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        category_filter: Optional[str] = None,
        apply_threshold: bool = True,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Execute retrieval and return (ranked_chunks, telemetry_dict)."""
        detected_cats = detect_query_categories(query) if self.enable_metadata_routing else []
        candidate_k = max(top_k * 3, 12)

        # Always run unrestricted dense search so cross-document or novel queries never get hidden
        dense_unrestricted = self.vector_store.similarity_search(
            query=query,
            top_k=candidate_k,
            category_filter=category_filter,
        )

        # If metadata router detected specific categories and no explicit filter was passed,
        # also run a category-scoped search and merge candidates (soft routing!).
        dense_routed: List[Dict[str, Any]] = []
        if not category_filter and detected_cats and self.enable_metadata_routing:
            dense_routed = self.vector_store.similarity_search(
                query=query,
                top_k=candidate_k,
                categories_in=detected_cats,
            )

        bm25_hits = (
            self._bm25_search(query=query, top_k=candidate_k, category_filter=category_filter)
            if self.enable_hybrid
            else []
        )

        # Reciprocal Rank Fusion (k = 60 standard)
        rrf_k = 60.0
        merged: Dict[str, Dict[str, Any]] = {}

        def add_list(items: List[Dict[str, Any]], weight: float, field: str) -> None:
            for rank, item in enumerate(items, start=1):
                cid = item["id"]
                if cid not in merged:
                    merged[cid] = {
                        "id": cid,
                        "text": item["text"],
                        "metadata": item["metadata"],
                        "dense_similarity": float(item.get("dense_similarity", 0.0)),
                        "bm25_score": float(item.get("bm25_score", 0.0)),
                        "rrf_score": 0.0,
                        "signals": [],
                    }
                else:
                    if item.get("dense_similarity", 0.0) > merged[cid]["dense_similarity"]:
                        merged[cid]["dense_similarity"] = float(item["dense_similarity"])
                    if item.get("bm25_score", 0.0) > merged[cid]["bm25_score"]:
                        merged[cid]["bm25_score"] = float(item["bm25_score"])
                merged[cid]["rrf_score"] += weight / (rrf_k + rank)
                if field not in merged[cid]["signals"]:
                    merged[cid]["signals"].append(field)

        add_list(dense_unrestricted, weight=1.0, field="dense")
        if dense_routed:
            add_list(dense_routed, weight=0.45, field="category_routed")
        if bm25_hits:
            add_list(bm25_hits, weight=0.85, field="bm25")

        # Small authority tie-breaker: prefer primary policy/table/exclusion chunks over FAQ duplicates
        for entry in merged.values():
            ctype = entry["metadata"].get("chunk_type", "policy")
            if ctype in {"policy", "exclusion"}:
                entry["rrf_score"] *= 1.06
            elif ctype == "table":
                entry["rrf_score"] *= 1.05
            # Slight lexical-coverage boost when query contains key exact terms missing from embedding
            q_toks = set(tokenize(query))
            if q_toks:
                doc_toks = set(tokenize(entry["text"]))
                overlap_ratio = len(q_toks & doc_toks) / len(q_toks)
                entry["lexical_overlap"] = overlap_ratio
            else:
                entry["lexical_overlap"] = 0.0

        ranked = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
        best_dense = max((c["dense_similarity"] for c in ranked), default=0.0)

        # Normalize final display score to [0, 1] using dense similarity blended with rank signal
        max_rrf = ranked[0]["rrf_score"] if ranked else 1.0
        for item in ranked:
            rrf_norm = item["rrf_score"] / max_rrf if max_rrf > 0 else 0.0
            blended = (0.65 * item["dense_similarity"]) + (0.35 * rrf_norm * max(best_dense, 0.45))
            item["relevance_score"] = round(max(0.0, min(1.0, blended)), 4)
            item["retrieval_method"] = (
                "hybrid_rrf" if ("dense" in item["signals"] and "bm25" in item["signals"])
                else "bm25_only" if item["signals"] == ["bm25"]
                else "dense_cosine"
            )

        # Relevance gating safeguard: drop clearly irrelevant chunks before passing to LLM
        if apply_threshold:
            accepted = [
                c
                for c in ranked
                if c["dense_similarity"] >= self.similarity_threshold
                or (self.enable_hybrid and c["bm25_score"] >= 6.0 and c["lexical_overlap"] >= 0.45 and c["dense_similarity"] >= (self.similarity_threshold - 0.12))
            ]
        else:
            accepted = ranked

        # Diversity safeguard: avoid filling top-k with >2 chunks from the exact same section
        selected: List[Dict[str, Any]] = []
        section_counts: Dict[Tuple[str, str], int] = {}
        for item in accepted:
            key = (item["metadata"].get("source", ""), item["metadata"].get("section", ""))
            # For cross-document queries, softly prefer covering each detected category
            if section_counts.get(key, 0) >= 2 and len(accepted) > top_k:
                continue
            selected.append(item)
            section_counts[key] = section_counts.get(key, 0) + 1
            if len(selected) >= top_k:
                break

        # Ensure cross-document queries pull at least 1 chunk from the 2nd detected category if available
        if len(detected_cats) >= 2 and selected:
            represented = {s["metadata"].get("category") for s in selected}
            for missing_cat in detected_cats[:2]:
                if missing_cat not in represented:
                    replacement = next(
                        (c for c in accepted if c["metadata"].get("category") == missing_cat and c not in selected),
                        None,
                    )
                    if replacement and len(selected) >= top_k:
                        selected[-1] = replacement
                        represented.add(missing_cat)
                    elif replacement:
                        selected.append(replacement)
                        represented.add(missing_cat)

        telemetry = {
            "detected_categories": detected_cats,
            "best_dense_similarity": round(best_dense, 4),
            "chunks_retrieved": len(ranked),
            "chunks_after_threshold": len(accepted),
            "hybrid_enabled": self.enable_hybrid,
        }
        return selected, telemetry
