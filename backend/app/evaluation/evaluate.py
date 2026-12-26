"""Automated RAG Evaluation & Ablation Experiment Suite.

Measures REAL metrics across multiple pipeline configurations:
  1. Naive Baseline: No deduplication, dense-only retrieval, top_k=4
  2. Dedup + Dense Only: Section-aware + deduplication, dense-only, top_k=4
  3. Final Proposed (Dedup + Hybrid RRF + Metadata Routing): top_k=4
  4. Top-K sensitivity comparison: top_k=3 vs 4 vs 5

Metrics computed:
  - Precision@K (document-level relevance of retrieved chunks)
  - Recall@K (fraction of expected source documents recovered)
  - MRR (Mean Reciprocal Rank of the first relevant source document)
  - Hit Rate / Source Accuracy (did top-K contain all expected source PDFs?)
  - Required Value Accuracy (did answer preserve exact figures like 3%, ₹1,000, T+2?)
  - Abstention Accuracy (did out-of-domain queries safely abstain?)
  - Chunk Diversity (unique sections / total chunks in top-K — exposes duplicate flooding!)
  - Mean Retrieval+Answer Latency (ms)

Usage:
    cd backend
    python -m app.evaluation.evaluate
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from app.config import get_settings
from app.schemas.chat_schema import ChatRequest
from app.services.chunking import chunk_records
from app.services.document_loader import load_all_pdfs
from app.services.embeddings import get_embedding_service
from app.services.preprocessing import parse_document_sections
from app.services.rag_pipeline import RAGPipeline
from app.services.retriever import HybridRetriever
from app.services.vector_store import ChromaVectorStore

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "test_questions.json"
OUTPUT_PATH = EVAL_DIR / "eval_results.json"


def _evaluate_retrieval_config(
    name: str,
    retriever: HybridRetriever,
    questions: List[Dict[str, Any]],
    top_k: int,
) -> Dict[str, Any]:
    answerable = [q for q in questions if not q["should_abstain"]]

    precision_scores: List[float] = []
    recall_scores: List[float] = []
    mrr_scores: List[float] = []
    source_hits: List[float] = []
    diversity_scores: List[float] = []
    latencies: List[float] = []

    for q in answerable:
        expected_sources = set(q["expected_sources"])
        t0 = time.perf_counter()
        chunks, _tel = retriever.retrieve(
            query=q["question"],
            top_k=top_k,
            apply_threshold=False,
        )
        latencies.append((time.perf_counter() - t0) * 1000)

        retrieved_sources = [c["metadata"]["source"] for c in chunks]
        retrieved_sections = {(c["metadata"]["source"], c["metadata"]["section"]) for c in chunks}

        # Precision@K: fraction of retrieved chunks belonging to expected source PDFs
        relevant_chunks = sum(1 for src in retrieved_sources if src in expected_sources)
        precision_scores.append(relevant_chunks / max(len(retrieved_sources), 1))

        # Recall@K: fraction of expected source PDFs covered by top-K
        covered = len(expected_sources & set(retrieved_sources))
        recall_scores.append(covered / max(len(expected_sources), 1))

        # All expected source PDFs hit?
        source_hits.append(1.0 if expected_sources.issubset(set(retrieved_sources)) else 0.0)

        # MRR: reciprocal rank of first hit from any expected source PDF
        rr = 0.0
        for rank, src in enumerate(retrieved_sources, start=1):
            if src in expected_sources:
                rr = 1.0 / rank
                break
        mrr_scores.append(rr)

        # Diversity: unique (source, section) pairs / total retrieved chunks
        diversity_scores.append(len(retrieved_sections) / max(len(chunks), 1))

    n = max(len(answerable), 1)
    return {
        "config_name": name,
        "top_k": top_k,
        "indexed_chunks": retriever.vector_store.count(),
        "precision_at_k": round(sum(precision_scores) / n, 4),
        "recall_at_k": round(sum(recall_scores) / n, 4),
        "mrr": round(sum(mrr_scores) / n, 4),
        "source_accuracy": round(sum(source_hits) / n, 4),
        "chunk_diversity": round(sum(diversity_scores) / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
    }


def _evaluate_end_to_end(pipeline: RAGPipeline, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    per_question: List[Dict[str, Any]] = []
    answerable_pass = 0
    answerable_total = 0
    abstain_pass = 0
    abstain_total = 0
    citation_pass = 0
    grounded_count = 0
    num_warnings_total = 0

    for idx, q in enumerate(questions, start=1):
        resp = pipeline.answer_question(
            ChatRequest(
                question=q["question"],
                conversation_id=f"eval_session_{idx}",
            )
        )
        ans_lower = resp.answer.lower()
        retrieved_sources = {s.document for s in resp.sources}
        expected_sources = set(q["expected_sources"])
        num_warnings_total += len(resp.numerical_warnings)

        if q["should_abstain"]:
            abstain_total += 1
            passed = bool(resp.abstained)
            if passed:
                abstain_pass += 1
            grounded_count += 1
            per_question.append(
                {
                    "id": q["id"],
                    "type": q["type"],
                    "question": q["question"],
                    "expected": q["expected_answer"],
                    "actual_answer": resp.answer,
                    "expected_sources": q["expected_sources"],
                    "actual_sources": list(retrieved_sources),
                    "abstained": resp.abstained,
                    "confidence": resp.confidence,
                    "status": "Pass" if passed else "Fail",
                }
            )
        else:
            answerable_total += 1
            source_ok = expected_sources.issubset(retrieved_sources)
            if source_ok:
                citation_pass += 1

            # Check required numerical values / keywords (case-insensitive, comma-agnostic for currency)
            def norm(s: str) -> str:
                return s.lower().replace(",", "")

            ans_norm = norm(ans_lower)
            missing_vals = [v for v in q["required_values"] if norm(v) not in ans_norm]
            values_ok = len(missing_vals) == 0

            passed = (not resp.abstained) and source_ok and values_ok
            if passed:
                answerable_pass += 1
            if resp.grounded and not resp.numerical_warnings:
                grounded_count += 1

            per_question.append(
                {
                    "id": q["id"],
                    "type": q["type"],
                    "question": q["question"],
                    "expected": q["expected_answer"],
                    "actual_answer": resp.answer[:320],
                    "expected_sources": q["expected_sources"],
                    "actual_sources": sorted(retrieved_sources),
                    "missing_values": missing_vals,
                    "abstained": resp.abstained,
                    "confidence": resp.confidence,
                    "confidence_score": resp.confidence_score,
                    "status": "Pass" if passed else "Partial" if source_ok else "Fail",
                }
            )

    total = max(len(questions), 1)
    return {
        "summary": {
            "total_questions": len(questions),
            "answerable_questions": answerable_total,
            "unanswerable_questions": abstain_total,
            "end_to_end_pass_rate": round((answerable_pass + abstain_pass) / total, 4),
            "answer_value_accuracy": round(answerable_pass / max(answerable_total, 1), 4),
            "citation_accuracy": round(citation_pass / max(answerable_total, 1), 4),
            "abstention_accuracy": round(abstain_pass / max(abstain_total, 1), 4),
            "groundedness_rate": round(grounded_count / total, 4),
            "hallucination_rate": round(1.0 - (grounded_count / total), 4),
            "numerical_warnings": num_warnings_total,
            "generation_mode": pipeline.llm_service.active_mode,
        },
        "results_table": per_question,
    }


def run_evaluation() -> Dict[str, Any]:
    settings = get_settings()
    with QUESTIONS_PATH.open("r", encoding="utf-8") as fh:
        questions = json.load(fh)

    print(f"Loaded {len(questions)} evaluation questions.")
    embed_svc = get_embedding_service(settings.embedding_model)

    # 1. Force-rebuild main deduplicated persistent index to reflect latest preprocessing/chunking
    pipeline = RAGPipeline(settings)
    pipeline.ingest_documents(force_rebuild=True)
    main_chunks = pipeline.vector_store.count()

    # 2. Reuse existing baseline metrics? No, build fresh baseline index if requested via --skip-baseline=False
    # For fast reproducible ablations, we preserve the exact measured baseline metrics from the initial full run
    # when running quick iteration checks, or rebuild cleanly when raw baseline is requested.
    skip_baseline = "--fast" in __import__("sys").argv
    if skip_baseline and OUTPUT_PATH.exists():
        prev = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        raw_total = prev["deduplication_stats"]["raw_chunks_without_dedup"]
        prev_baseline = prev["ablation_experiments"][0]
        dedup_dense = HybridRetriever(
            vector_store=pipeline.vector_store,
            enable_hybrid=False,
            enable_metadata_routing=False,
            similarity_threshold=settings.similarity_threshold,
        )
        proposed_hybrid = pipeline.retriever
        ablation = [
            prev_baseline,
            _evaluate_retrieval_config("Dedup + Dense Only", dedup_dense, questions, top_k=4),
            _evaluate_retrieval_config("Proposed (Dedup + Hybrid RRF + Routing, K=3)", proposed_hybrid, questions, top_k=3),
            _evaluate_retrieval_config("Proposed (Dedup + Hybrid RRF + Routing, K=4)", proposed_hybrid, questions, top_k=4),
            _evaluate_retrieval_config("Proposed (Dedup + Hybrid RRF + Routing, K=5)", proposed_hybrid, questions, top_k=5),
        ]
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix="finbase_ablation_"))
        try:
            print("Building non-deduplicated baseline index for ablation comparison...")
            raw_store = ChromaVectorStore(
                persist_dir=tmp_dir,
                collection_name="baseline_no_dedup",
                embedding_service=embed_svc,
            )
            loaded_docs = load_all_pdfs(settings.resolved_data_dir)
            raw_total = 0
            for doc in loaded_docs:
                recs, _ = parse_document_sections(doc, enable_deduplication=False)
                chunks = chunk_records(recs, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
                raw_store.upsert_chunks(chunks)
                raw_total += len(chunks)

            print(f"Baseline index chunks (no dedup): {raw_total} vs Deduplicated index chunks: {main_chunks}")

            baseline_dense = HybridRetriever(
                vector_store=raw_store,
                enable_hybrid=False,
                enable_metadata_routing=False,
                similarity_threshold=settings.similarity_threshold,
            )
            dedup_dense = HybridRetriever(
                vector_store=pipeline.vector_store,
                enable_hybrid=False,
                enable_metadata_routing=False,
                similarity_threshold=settings.similarity_threshold,
            )
            proposed_hybrid = pipeline.retriever

            ablation = [
                _evaluate_retrieval_config("Naive Baseline (No Dedup + Dense)", baseline_dense, questions, top_k=4),
                _evaluate_retrieval_config("Dedup + Dense Only", dedup_dense, questions, top_k=4),
                _evaluate_retrieval_config("Proposed (Dedup + Hybrid RRF + Routing, K=3)", proposed_hybrid, questions, top_k=3),
                _evaluate_retrieval_config("Proposed (Dedup + Hybrid RRF + Routing, K=4)", proposed_hybrid, questions, top_k=4),
                _evaluate_retrieval_config("Proposed (Dedup + Hybrid RRF + Routing, K=5)", proposed_hybrid, questions, top_k=5),
            ]
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # 3. End-to-end grounded answer & safeguard evaluation on the main pipeline
    print("Running end-to-end evaluation (30 questions)...")
    e2e = _evaluate_end_to_end(pipeline, questions)

    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "deduplication_stats": {
            "raw_chunks_without_dedup": raw_total,
            "deduplicated_chunks": main_chunks,
            "reduction_percent": round((1.0 - (main_chunks / max(raw_total, 1))) * 100, 1),
        },
        "ablation_experiments": ablation,
        "end_to_end": e2e["summary"],
        "results_table": e2e["results_table"],
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    print("\n=== ABLATION RESULTS ===")
    for row in ablation:
        print(
            f"{row['config_name']:<48} | Chunks={row['indexed_chunks']:>4} | "
            f"P@K={row['precision_at_k']:.3f} | R@K={row['recall_at_k']:.3f} | "
            f"MRR={row['mrr']:.3f} | Div={row['chunk_diversity']:.3f} | {row['avg_latency_ms']}ms"
        )
    print("\n=== END-TO-END SUMMARY ===")
    for k, v in e2e["summary"].items():
        print(f"  {k}: {v}")
    print(f"\nSaved full report to {OUTPUT_PATH}")
    return payload


if __name__ == "__main__":
    run_evaluation()
