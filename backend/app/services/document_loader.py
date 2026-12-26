"""PDF extraction using PyMuPDF (fitz) for prose and pdfplumber for structured tables."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf as fitz  # PyMuPDF
import pdfplumber

from app.config import DOCUMENT_REGISTRY

logger = logging.getLogger(__name__)


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of a PDF file for idempotent incremental indexing."""
    sha = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _clean_cell(cell: Optional[str]) -> str:
    if not cell:
        return ""
    text = re.sub(r"\s+", " ", str(cell)).strip()
    return text


def format_table_as_structured_text(table: List[List[Optional[str]]]) -> str:
    """Convert an extracted table into Key: Value records so columns never decouple from headers."""
    if not table or len(table) < 2:
        return ""

    headers = [_clean_cell(h) for h in table[0]]
    if not any(headers):
        return ""

    lines: List[str] = []
    for row in table[1:]:
        values = [_clean_cell(c) for c in row]
        if not any(values):
            continue
        pairs = []
        for idx, header in enumerate(headers):
            val = values[idx] if idx < len(values) else ""
            if header and val:
                pairs.append(f"{header}: {val}")
            elif val:
                pairs.append(val)
        if pairs:
            lines.append(" | ".join(pairs))

    return "\n".join(lines)


def _extract_doc_header_metadata(first_page_text: str, filename: str) -> Dict[str, Any]:
    """Read official registry metadata and verify Document Code / Effective Date from page 1."""
    reg = DOCUMENT_REGISTRY.get(filename, {})
    code_match = re.search(r"Document Code:\s*([A-Z0-9\-]+)", first_page_text)
    date_match = re.search(r"Effective Date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})", first_page_text)

    return {
        "source": filename,
        "title": reg.get("title", filename),
        "short_name": reg.get("short_name", filename),
        "category": reg.get("category", "general"),
        "document_code": code_match.group(1) if code_match else reg.get("document_code", "UNKNOWN"),
        "effective_date": reg.get("effective_date", "2026-10-01"),
        "effective_date_display": date_match.group(1) if date_match else "October 1, 2026",
        "authority": reg.get("authority", "FinBase"),
    }


def _extract_tables_by_page(pdf_path: Path) -> Dict[int, List[str]]:
    """Use pdfplumber to extract aligned tables per 1-indexed page number."""
    tables_by_page: Dict[int, List[str]] = {}
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                extracted = page.extract_tables() or []
                formatted = []
                for tbl in extracted:
                    txt = format_table_as_structured_text(tbl)
                    if txt:
                        formatted.append(txt)
                if formatted:
                    tables_by_page[page_idx] = formatted
    except Exception as exc:
        logger.warning("pdfplumber table extraction failed for %s: %s", pdf_path.name, exc)
    return tables_by_page


def load_pdf_document(pdf_path: Path) -> Dict[str, Any]:
    """Extract text and structured tables from a single FinBase PDF with full metadata."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    file_hash = compute_file_hash(pdf_path)
    tables_by_page = _extract_tables_by_page(pdf_path)

    pages: List[Dict[str, Any]] = []
    with fitz.open(str(pdf_path)) as doc:
        if len(doc) == 0:
            raise ValueError(f"PDF file is empty: {pdf_path.name}")
        first_page_text = doc[0].get_text("text") or ""
        doc_meta = _extract_doc_header_metadata(first_page_text, pdf_path.name)
        doc_meta["file_hash"] = file_hash
        doc_meta["total_pages"] = len(doc)

        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            pages.append(
                {
                    "page": idx,
                    "text": raw_text,
                    "tables": tables_by_page.get(idx, []),
                    "metadata": {**doc_meta, "page": idx},
                }
            )

    logger.info(
        "Loaded %s (%d pages, %d pages with tables, hash=%s)",
        pdf_path.name,
        len(pages),
        len(tables_by_page),
        file_hash[:10],
    )
    return {"metadata": doc_meta, "pages": pages}


def load_all_pdfs(data_dir: Path) -> List[Dict[str, Any]]:
    """Load all FinBase PDFs sorted by filename from the data directory."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    return [load_pdf_document(pdf_path) for pdf_path in pdf_files]
