"""Financial text cleaning, symbol repair, section parsing, and near-duplicate deduplication."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

# Corrupted glyph characters emitted by PDF extraction where the ₹ (U+20B9) rupee sign was drawn.
# Direct inspection of all 6 FinBase PDFs across 151 pages revealed:
#   - PyMuPDF prose extraction maps ₹ -> ASCII 'I' (0x49), e.g., 'I1,000', 'I50,00,000', 'I1.2L'
#   - pdfplumber (pdfminer.six) table extraction maps ₹ -> ASCII 'n' (0x6e), e.g., 'n1,00,000', 'n1L', 'n10L'
#   - OCR / some readers map ₹ -> '■' / '□' / '\ufffd'
CORRUPTED_RUPEE_PATTERN = re.compile(r"[\u25a0\u25a1\u25aa\ufffd\uf0b7](?=\s*\d)")
CMAP_RUPEE_PATTERN = re.compile(r"\b[In](?=\d[\d,\.]*(?:[LkKmM])?\b)")
# Also catch standalone square glyph before currency words/digits with optional space
MARKDOWN_BOLD_PATTERN = re.compile(r"\*\*(.+?)\*\*")
MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\(#[^)]+\)")

# Heading patterns inside FinBase PDFs
MAIN_SECTION_RE = re.compile(
    r"^(Section\s+(?:[A-Z]+-EXT-\d+|\d+(?:\.\d+)?)\s*:\s*.+?)$"
)
SUB_SECTION_RE = re.compile(r"^(\d+\.\d+\s+[A-Z][^\n]{3,90})$")
FAQ_RE = re.compile(r"^(Q\d{3}\s*:\s*.+)$")


def normalize_rupee_symbols(text: str) -> str:
    """Repair corrupted glyphs (■ / □ / \ufffd, PyMuPDF 'I', pdfplumber 'n') representing ₹ before numbers.

    This preserves every exact numerical value (e.g., I1,00,000 or n1,00,000 -> ₹1,00,000) without altering digits.
    """
    text = CORRUPTED_RUPEE_PATTERN.sub("₹", text)
    text = CMAP_RUPEE_PATTERN.sub("₹", text)
    return text


def clean_text(raw_text: str) -> str:
    """Clean extracted PDF prose while strictly preserving headings, symbols, and numbers."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ")

    # Repair corrupted rupee symbols before digits
    text = normalize_rupee_symbols(text)

    # Strip leftover markdown formatting artifacts seen in the generated PDFs
    text = MARKDOWN_BOLD_PATTERN.sub(r"\1", text)
    text = MARKDOWN_LINK_PATTERN.sub(r"\1", text)

    # Fix soft-hyphenated line breaks inside words (e.g. "fore-\nclosure" -> "foreclosure")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)

    # Normalize horizontal whitespace per line while keeping line boundaries for headings/bullets
    cleaned_lines: List[str] = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        # Skip pure page numbers like "Page 3 of 25" or "- 3 -"
        if re.fullmatch(r"(?:Page\s+\d+(?:\s+of\s+\d+)?|[-–—]\s*\d+\s*[-–—]|\d+)", line, re.IGNORECASE):
            continue
        cleaned_lines.append(line)

    # Remove excessive blank lines (keep max 1 blank line for paragraph breaks)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _join_broken_lines_in_block(block_text: str) -> str:
    """Join wrapped PDF lines within a paragraph while keeping bullet/key-value/heading lines intact."""
    lines = block_text.split("\n")
    if not lines:
        return ""

    out: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if out and out[-1] != "":
                out.append("")
            continue

        is_structural = (
            stripped.startswith(("•", "-", "*", "|", "Q0", "Q1", "Section "))
            or bool(re.match(r"^\d+\.\s", stripped))
            or bool(re.match(r"^\d+\.\d+\s", stripped))
            or bool(re.match(r"^[A-Z][A-Za-z0-9 &/\-()]+:\s", stripped))
        )

        if not out or out[-1] == "" or is_structural:
            out.append(stripped)
        else:
            prev = out[-1]
            prev_ends_sentence = prev.endswith((".", ":", "?", "!", ";", ")"))
            if prev_ends_sentence:
                out.append(stripped)
            else:
                out[-1] = f"{prev} {stripped}"

    return "\n".join(out).strip()


def _template_fingerprint(text: str) -> str:
    """Create a normalized fingerprint that detects near-duplicate boilerplate & repeated FAQs.

    Strips incrementing clause IDs, rotating audit/node numbers, and boilerplate FAQ footer
    metadata so identical repeated FAQs (e.g., Q007/Q017/Q027) and identical boilerplate
    sections (e.g., Sections 6-20) collapse to a single canonical record, while genuinely
    distinct policy clauses and numeric terms remain completely separate.
    """
    # For FAQ items, fingerprint the actual Question + Answer sentence(s), ignoring the
    # synthetic rotating footer bullets ("• Applicability...", "• Switch Route...", etc.)
    lines = text.splitlines()
    if lines and re.match(r"^Q\d{3}\s*:", lines[0].strip()):
        core_lines = []
        for ln in lines:
            if ln.strip().startswith(("•", "-")) and any(
                k in ln.lower()
                for k in [
                    "applicability:", "verification note:", "exception criteria:",
                    "escalation sla:", "instrument category:", "risk-o-meter rating:",
                    "tax implication:", "verification reference:", "switch route:",
                    "reconciliation code:", "dispute turnaround time:", "tier scope:",
                    "billing engine code:", "customer notification:", "dispute window:",
                    "account classification:", "verification engine:", "statement proof:",
                    "support resolution sla:", "verification protocol:", "security event log:",
                    "escalation protocol:", "regulatory reporting window:",
                ]
            ):
                continue
            core_lines.append(ln)
        fp = " ".join(core_lines).lower()
    else:
        fp = text.lower()

    # Mask incrementing clause/reference codes & FAQ/section counters (NOT financial figures!)
    fp = re.sub(r"\b(wlth|pay|cc|sav|pl|sec|met|fb|reg|ext|wlt|kyc)[a-z0-9\-]*\b", "<CODE>", fp)
    fp = re.sub(r"\bq\d{3}\b", "<QID>", fp)
    fp = re.sub(r"\b(clause|standard|protocol|rule|guideline|case|inquiry|node|batch job|risk level)\s+\d+(?:\.\d+)?", r"\1 <N>", fp)
    fp = re.sub(r"\bsection\s+\d+\b", "section <N>", fp)
    fp = re.sub(r"\(\s*[a-z ]+?\d+\s*\)", "(<TAG>)", fp)
    fp = re.sub(r"\s+", " ", fp).strip()
    return hashlib.sha1(fp.encode("utf-8")).hexdigest()


def parse_document_sections(
    loaded_doc: Dict[str, Any],
    enable_deduplication: bool = True,
) -> Tuple[List[Dict[str, Any]], int]:
    """Parse a loaded PDF into clean section/FAQ/table records with optional deduplication.

    Returns (records, duplicates_removed_count).
    """
    doc_meta = loaded_doc["metadata"]
    pages = loaded_doc["pages"]

    # Build a continuous line stream tagged with exact 1-indexed page numbers
    tagged_lines: List[Tuple[int, str]] = []
    page_tables: Dict[int, List[str]] = {}

    for page_obj in pages:
        page_num = page_obj["page"]
        cleaned = clean_text(page_obj["text"])
        if page_obj.get("tables"):
            page_tables[page_num] = [clean_text(t) for t in page_obj["tables"]]
        for line in cleaned.split("\n"):
            tagged_lines.append((page_num, line))

    # Segment into logical sections / FAQs, skipping Table of Contents bullet dumps
    raw_records: List[Dict[str, Any]] = []
    current_section = "Overview & Metadata"
    current_type = "policy"
    current_clause: str | None = None
    current_page = 1
    current_lines: List[str] = []
    in_toc = False

    def flush() -> None:
        if not current_lines:
            return
        body = _join_broken_lines_in_block("\n".join(current_lines))
        if not body or len(body) < 25:
            return
        raw_records.append(
            {
                "text": body,
                "section": current_section,
                "chunk_type": current_type,
                "clause_id": current_clause,
                "page": current_page,
                "metadata": {
                    **doc_meta,
                    "section": current_section,
                    "page": current_page,
                    "chunk_type": current_type,
                    "clause_id": current_clause or "",
                },
            }
        )

    for page_num, line in tagged_lines:
        stripped = line.strip()
        if not stripped:
            current_lines.append("")
            continue

        if stripped.lower() == "table of contents":
            in_toc = True
            continue

        sec_match = MAIN_SECTION_RE.match(stripped)
        if sec_match:
            if in_toc:
                in_toc = False
            flush()
            current_section = sec_match.group(1).strip()
            current_type = "faq_header" if "FAQ Directory" in current_section else "policy"
            if "Exclusions" in current_section:
                current_type = "exclusion"
            current_clause = None
            current_page = page_num
            current_lines = [current_section]
            continue

        # Skip TOC bullet links while inside TOC
        if in_toc:
            if stripped.startswith(("•", "-")):
                continue
            in_toc = False

        faq_match = FAQ_RE.match(stripped)
        if faq_match:
            flush()
            # Keep parent section label concise for FAQ citations
            q_label = faq_match.group(1).strip()
            qid_match = re.match(r"^(Q\d{3})\s*:", q_label)
            qid = qid_match.group(1) if qid_match else "FAQ"
            current_section = f"FAQ Directory ({qid})"
            current_type = "faq"
            current_clause = qid
            current_page = page_num
            current_lines = [q_label]
            continue

        sub_match = SUB_SECTION_RE.match(stripped)
        if sub_match and current_type != "faq":
            flush()
            current_section = f"Section {sub_match.group(1).strip()}"
            current_type = "policy"
            current_clause = sub_match.group(1).split()[0]
            current_page = page_num
            current_lines = [sub_match.group(1).strip()]
            continue

        # Capture inline reference clause code (e.g., [Reference Policy Section: Clause PL-REG-001])
        clause_match = re.search(r"Clause\s+([A-Z0-9\-]+)", stripped)
        if clause_match and not current_clause:
            current_clause = clause_match.group(1)

        current_lines.append(stripped)

    flush()

    # Append cleanly formatted structured tables from pdfplumber as dedicated records
    # so table headers and numeric values stay tightly bound during retrieval.
    section_for_page: Dict[int, str] = {}
    for rec in raw_records:
        section_for_page.setdefault(rec["page"], rec["section"])

    for page_num, tbl_list in sorted(page_tables.items()):
        for tbl_idx, tbl_text in enumerate(tbl_list, start=1):
            if len(tbl_text.strip()) < 20:
                continue
            sec_name = section_for_page.get(page_num, f"Schedule Table (Page {page_num})")
            raw_records.append(
                {
                    "text": f"Structured Table — {sec_name} ({doc_meta['short_name']}):\n{tbl_text}",
                    "section": sec_name,
                    "chunk_type": "table",
                    "clause_id": f"TBL-P{page_num}-{tbl_idx}",
                    "page": page_num,
                    "metadata": {
                        **doc_meta,
                        "section": sec_name,
                        "page": page_num,
                        "chunk_type": "table",
                        "clause_id": f"TBL-P{page_num}-{tbl_idx}",
                    },
                }
            )

    # Filter out trivial FAQ Directory header-only stubs
    filtered = [r for r in raw_records if not (r["chunk_type"] == "faq_header" and len(r["text"]) < 100)]

    if not enable_deduplication:
        return filtered, 0

    # Near-duplicate deduplication preserving clause-code provenance
    seen_fp: Dict[str, Dict[str, Any]] = {}
    deduped: List[Dict[str, Any]] = []
    duplicates_removed = 0

    for rec in filtered:
        # Never drop explicit overview/exclusion records
        if rec["chunk_type"] in {"exclusion"}:
            deduped.append(rec)
            continue

        fp = _template_fingerprint(rec["text"])
        if fp in seen_fp:
            duplicates_removed += 1
            kept = seen_fp[fp]
            existing_count = int(kept["metadata"].get("duplicate_count", 0)) + 1
            kept["metadata"]["duplicate_count"] = existing_count
            if rec.get("clause_id"):
                refs = kept["metadata"].get("related_clauses", "")
                if refs:
                    kept["metadata"]["related_clauses"] = f"{refs},{rec['clause_id']}"[:250]
                else:
                    kept["metadata"]["related_clauses"] = rec["clause_id"]
            continue

        rec["metadata"]["duplicate_count"] = 0
        seen_fp[fp] = rec
        deduped.append(rec)

    logger.info(
        "Preprocessed %s: %d raw records -> %d unique records (%d near-duplicates collapsed)",
        doc_meta["source"],
        len(filtered),
        len(deduped),
        duplicates_removed,
    )
    return deduped, duplicates_removed
