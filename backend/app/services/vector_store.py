"""Persistent ChromaDB vector store with SHA-256 hash-based incremental indexing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.services.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """Manages a persistent ChromaDB collection with cosine distance and safe upserts.

    Avoids duplicate indexing by checking stored per-document SHA-256 hashes before
    inserting chunks. If a PDF is unchanged, its vectors are kept intact; if updated,
    only that PDF's old chunks are replaced.
    """

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str,
        embedding_service: EmbeddingService,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_service = embedding_service
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def collection(self):
        return self._collection

    def count(self) -> int:
        return int(self._collection.count())

    def get_indexed_hashes(self) -> Dict[str, str]:
        """Return mapping of {source_filename: file_hash} currently stored."""
        if self.count() == 0:
            return {}
        data = self._collection.get(include=["metadatas"])
        hashes: Dict[str, str] = {}
        for meta in data.get("metadatas") or []:
            src = meta.get("source")
            fhash = meta.get("file_hash")
            if src and fhash and src not in hashes:
                hashes[src] = fhash
        return hashes

    def get_document_chunk_counts(self) -> Dict[str, int]:
        if self.count() == 0:
            return {}
        data = self._collection.get(include=["metadatas"])
        counts: Dict[str, int] = {}
        for meta in data.get("metadatas") or []:
            src = meta.get("source", "unknown")
            counts[src] = counts.get(src, 0) + 1
        return counts

    def delete_document(self, source_filename: str) -> None:
        self._collection.delete(where={"source": source_filename})

    def reset_collection(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: List[Dict[str, Any]], batch_size: int = 64) -> int:
        if not chunks:
            return 0
        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [c["id"] for c in batch]
            texts = [c["text"] for c in batch]
            metadatas = [c["metadata"] for c in batch]
            vectors = self.embedding_service.embed_documents(texts)
            self._collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=vectors,
            )
            total += len(batch)
        return total

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Return all stored chunks (used to construct the in-memory BM25 index)."""
        if self.count() == 0:
            return []
        data = self._collection.get(include=["documents", "metadatas"])
        docs: List[Dict[str, Any]] = []
        ids = data.get("ids") or []
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        for cid, text, meta in zip(ids, documents, metadatas):
            docs.append({"id": cid, "text": text, "metadata": meta})
        return docs

    def similarity_search(
        self,
        query: str,
        top_k: int = 6,
        category_filter: Optional[str] = None,
        categories_in: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Dense cosine similarity search returning scores in [0, 1] (higher = more similar)."""
        if self.count() == 0:
            return []

        query_vec = self.embedding_service.embed_query(query)
        where_clause: Optional[Dict[str, Any]] = None
        if category_filter:
            where_clause = {"category": category_filter}
        elif categories_in and len(categories_in) == 1:
            where_clause = {"category": categories_in[0]}
        elif categories_in and len(categories_in) > 1:
            where_clause = {"category": {"$in": categories_in}}

        results = self._collection.query(
            query_embeddings=[query_vec],
            n_results=min(top_k, self.count()),
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        hits: List[Dict[str, Any]] = []
        for cid, text, meta, dist in zip(ids, documents, metadatas, distances):
            # Chroma cosine distance = 1 - cosine_similarity
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                {
                    "id": cid,
                    "text": text,
                    "metadata": meta,
                    "dense_similarity": similarity,
                    "distance": float(dist),
                }
            )
        return hits

    def get_chunks_by_source_page(self, source: str, page: int) -> List[Dict[str, Any]]:
        data = self._collection.get(
            where={"$and": [{"source": source}, {"page": page}]},
            include=["documents", "metadatas"],
        )
        out: List[Dict[str, Any]] = []
        for cid, text, meta in zip(
            data.get("ids") or [],
            data.get("documents") or [],
            data.get("metadatas") or [],
        ):
            out.append({"id": cid, "text": text, "metadata": meta})
        return out
