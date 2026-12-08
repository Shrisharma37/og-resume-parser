"""
src/extractors/docx_extractor.py
Optimized DOCX text and hyperlink extraction preserving document-body reading order.
Traverses paragraphs and tables sequentially via OpenXML body elements.

Flow Role:
    orchestrator.extract_document_data() [.docx]
      -> extract_docx_data() (header/footer -> OpenXML body paragraphs & tables -> rel hyperlinks)
      -> Appends Embedded Links block -> Flows into text_normalizer.normalize_resume_text()
"""

from __future__ import annotations

import hashlib
import io
import logging
from typing import Any, Dict, List, Set, Union

import docx
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

logger = logging.getLogger(__name__)


# =========================================================================
# SECTION 1: OpenXML Node Extractors (Paragraphs, Hyperlinks, Nested Tables)
# =========================================================================
def _extract_paragraph_text(paragraph: Paragraph) -> str:
    """
    Extracts full visible text from a paragraph including text nested inside <w:hyperlink>
    elements (which python-docx's `Paragraph.text` property skips).
    """
    try:
        texts = [node.text for node in paragraph._p.iter(qn("w:t")) if node.text]
        return "".join(texts).strip()
    except Exception:
        return (paragraph.text or "").strip()


def _extract_hyperlinks_from_paragraph(paragraph: Paragraph, doc: docx.Document) -> Set[str]:
    """
    Extracts embedded hyperlink URLs from a paragraph by inspecting <w:hyperlink> nodes.
    """
    urls: Set[str] = set()
    try:
        for child in paragraph._p.iter(qn("w:hyperlink")):
            r_id = child.attrib.get(qn("r:id"))
            if r_id and r_id in doc.part.rels:
                rel = doc.part.rels[r_id]
                target = getattr(rel, "target_ref", None)
                if target and target.startswith(("http://", "https://", "mailto:")):
                    urls.add(target)
    except Exception as exc:
        logger.debug("Failed to extract paragraph hyperlinks: %s", exc)
    return urls


def _extract_cell_text_and_nested(cell: Any, doc: docx.Document, hyperlinks: Set[str]) -> str:
    """
    Extracts paragraph text, hyperlink URLs, and nested table rows from a DOCX cell
    while preserving logical reading order.
    """
    cell_parts: List[str] = []
    seen_parts: Set[str] = set()

    for child in cell._tc:
        if child.tag.endswith("p"):
            p = Paragraph(child, doc)
            hyperlinks.update(_extract_hyperlinks_from_paragraph(p, doc))
            p_text = _extract_paragraph_text(p)
            if p_text and p_text not in seen_parts:
                seen_parts.add(p_text)
                cell_parts.append(p_text)
        elif child.tag.endswith("tbl"):
            nested_tbl = Table(child, doc)
            nested_rows = _extract_table_rows(nested_tbl, doc, hyperlinks)
            for nr in nested_rows:
                if nr and nr not in seen_parts:
                    seen_parts.add(nr)
                    cell_parts.append(nr)

    return " ".join(cell_parts).strip()


def _extract_table_rows(tbl: Table, doc: docx.Document, hyperlinks: Set[str]) -> List[str]:
    """Extracts deduplicated cell rows from a DOCX table including nested tables."""
    rows_out: List[str] = []
    for row in tbl.rows:
        row_cells: List[str] = []
        seen_cell_text: Set[str] = set()
        for cell in row.cells:
            c_text = _extract_cell_text_and_nested(cell, doc, hyperlinks)
            if c_text and c_text not in seen_cell_text:
                seen_cell_text.add(c_text)
                row_cells.append(c_text)

        if row_cells:
            rows_out.append(" | ".join(row_cells))
    return rows_out


# =========================================================================
# SECTION 2: Sequential Document Traversal & Output Contract Assembly
# Next -> Output dict flows to text_normalizer.normalize_resume_text(doc_type="docx").
# =========================================================================
def extract_docx_data(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """
    Extracts text and hyperlinks from a DOCX file while strictly preserving
    the sequential reading order between paragraphs, tables, nested tables,
    and hyperlink display text.
    """
    lower_name = filename.lower()
    if lower_name.endswith(".doc"):
        raise ValueError(
            "Legacy .doc binary format is not supported directly. "
            "Please convert the file to .docx or .pdf."
        )

    file_hash = hashlib.sha256(file_bytes).hexdigest()
    file_size = len(file_bytes)

    try:
        doc = docx.Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to open DOCX document '{filename}': {exc}") from exc

    full_text_blocks: List[str] = []
    hyperlinks: Set[str] = set()
    headers_footers: List[str] = []

    # Collect section headers and footers (deduplicated) for contact/metadata coverage
    try:
        seen_hf: Set[str] = set()
        for section in doc.sections:
            for hf in (section.header, section.footer):
                if hf is None:
                    continue
                for p in hf.paragraphs:
                    hyperlinks.update(_extract_hyperlinks_from_paragraph(p, doc))
                    t = _extract_paragraph_text(p)
                    if t and t not in seen_hf:
                        seen_hf.add(t)
                        headers_footers.append(t)
    except Exception as hf_err:
        logger.debug("Header/footer inspection skipped: %s", hf_err)

    # Iterate through child elements of the document body in order
    for element in doc.element.body:
        # Paragraph element (<w:p>)
        if element.tag.endswith("p"):
            p = Paragraph(element, doc)
            text = _extract_paragraph_text(p)
            if text:
                full_text_blocks.append(text)
            para_links = _extract_hyperlinks_from_paragraph(p, doc)
            hyperlinks.update(para_links)

        # Table element (<w:tbl>) including nested tables
        elif element.tag.endswith("tbl"):
            tbl = Table(element, doc)
            full_text_blocks.extend(_extract_table_rows(tbl, doc, hyperlinks))

    # Also inspect document-level relationships for any leftover embedded links
    try:
        for rel in doc.part.rels.values():
            if "hyperlink" in getattr(rel, "reltype", ""):
                target = getattr(rel, "target_ref", None)
                if target and target.startswith(("http://", "https://", "mailto:")):
                    hyperlinks.add(target)
    except Exception:
        pass

    extracted_text = "\n".join(full_text_blocks)

    # Append embedded links cleanly at the end for downstream parsers
    if hyperlinks:
        extracted_text += "\n\nEmbedded Links:\n" + "\n".join(sorted(hyperlinks))

    return {
        "text": extracted_text,
        "is_scanned": False,
        "file_hash": file_hash,
        "file_size": file_size,
        "file_name": filename,
        "hyperlinks": hyperlinks,
        "headers_footers": headers_footers,
        "page_count": 1,
    }


# Backwards compatibility alias
extract_docx = extract_docx_data