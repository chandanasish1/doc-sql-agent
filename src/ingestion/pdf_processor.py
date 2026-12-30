"""PDF processor: extracts per-page text, detects visual pages (tables/charts), and renders 150-DPI PNGs."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Filename convention helper: AAPL_FY25_Q1_*.pdf or MSFT_FY25_Q4_*.pdf
_COMPANY_MAP = {
    "AAPL": "Apple",
    "APPLE": "Apple",
    "MSFT": "Microsoft",
    "MICROSOFT": "Microsoft",
}


class DocumentMetadata(BaseModel):
    """Canonical metadata derived from a PDF filename and content."""

    source_doc: str
    company: str
    fiscal_year: int
    quarter: Literal["Q1", "Q2", "Q3", "Q4", "FY"]


class ProcessedPage(BaseModel):
    """Extracted text and visual-classification metadata for a single PDF page."""

    source_doc: str
    company: str
    fiscal_year: int
    quarter: str
    page_num: int = Field(ge=1)
    text: str
    has_table: bool = False
    has_chart_or_image: bool = False
    table_count: int = 0
    image_count: int = 0
    drawing_count: int = 0
    is_visual_page: bool = False
    png_path: str | None = None


def infer_document_metadata(pdf_path: Path) -> DocumentMetadata:
    """Infer canonical company, fiscal year, and quarter from filename."""
    stem = pdf_path.stem.upper()
    company = "Unknown"
    for key, canonical in _COMPANY_MAP.items():
        if key in stem:
            company = canonical
            break

    # Match FY25 / FY2025 / 2025
    fy_match = re.search(r"FY\s*(20\d{2}|\d{2})", stem)
    if fy_match:
        raw_year = int(fy_match.group(1))
        fiscal_year = 2000 + raw_year if raw_year < 100 else raw_year
    else:
        yr_match = re.search(r"(20\d{2})", stem)
        fiscal_year = int(yr_match.group(1)) if yr_match else 2025

    q_match = re.search(r"\b(Q[1-4])\b|_(Q[1-4])_|(Q[1-4])", stem)
    if q_match:
        quarter = next(g for g in q_match.groups() if g is not None)
    elif "10-K" in stem or "10K" in stem or "ANNUAL" in stem:
        quarter = "FY"
    else:
        quarter = "Q4"

    return DocumentMetadata(
        source_doc=pdf_path.name,
        company=company,
        fiscal_year=fiscal_year,
        quarter=quarter,  # type: ignore[arg-type]
    )


def _page_looks_tabular_text(text: str) -> bool:
    """Fallback heuristic for borderless financial tables common in SEC/Apple statements."""
    if not text:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    numeric_lines = 0
    for ln in lines:
        # Count lines containing >= 2 financial numbers (e.g., '94,930   89,498')
        nums = re.findall(r"(?:\$?\s*\(?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?%?)", ln)
        if len(nums) >= 2:
            numeric_lines += 1
    return numeric_lines >= 5


def _page_looks_like_chart(drawings_count: int, image_count: int, text: str) -> bool:
    """Detect embedded charts/diagrams via image blocks or dense vector drawing primitives."""
    if image_count >= 1:
        # Ignore tiny icons? Checked at caller via image bbox area when available.
        return True
    lower = text.lower()
    chart_keywords = ("revenue by", "operating income", "year-over-year", "yoy", "in billions", "slide", "% growth")
    if drawings_count >= 25 and any(k in lower for k in chart_keywords):
        return True
    return drawings_count >= 80


def process_pdf(
    pdf_path: Path,
    pages_output_dir: Path,
    dpi: int = 150,
    render_all_visual_pages: bool = True,
) -> list[ProcessedPage]:
    """Extract per-page text, classify visual pages, and render visual pages as PNGs.

    Args:
        pdf_path: Path to source PDF.
        pages_output_dir: Root directory where rendered page PNGs are stored.
        dpi: Render DPI (default 150, crisp enough for dense financial tables).
        render_all_visual_pages: Whether to render detected table/chart pages to disk.
    """
    meta = infer_document_metadata(pdf_path)
    doc_img_dir = pages_output_dir / pdf_path.stem
    if render_all_visual_pages:
        doc_img_dir.mkdir(parents=True, exist_ok=True)

    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    results: list[ProcessedPage] = []

    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc):
            page_num = idx + 1
            raw_text = page.get_text("text") or ""

            # Detect structured tables via PyMuPDF
            try:
                table_finder = page.find_tables()
                table_count = len(table_finder.tables) if table_finder else 0
            except Exception as exc:
                logger.debug("find_tables failed on %s p%d: %s", pdf_path.name, page_num, exc)
                table_count = 0

            has_table = table_count > 0 or _page_looks_tabular_text(raw_text)

            # Filter out tiny decorative images (e.g., 16x16 logos) when checking charts
            substantial_images = 0
            page_area = max(page.rect.width * page.rect.height, 1.0)
            for img in page.get_images(full=True):
                xref = img[0]
                rects = page.get_image_rects(xref)
                for r in rects:
                    if (r.width * r.height) / page_area >= 0.03:
                        substantial_images += 1
                        break

            try:
                drawings_count = len(page.get_drawings())
            except Exception:
                drawings_count = 0

            has_chart_or_image = _page_looks_like_chart(drawings_count, substantial_images, raw_text)
            is_visual = has_table or has_chart_or_image

            png_path_str: str | None = None
            if is_visual and render_all_visual_pages:
                png_path = doc_img_dir / f"page_{page_num:03d}.png"
                if not png_path.exists():
                    pix = page.get_pixmap(matrix=matrix, alpha=False)
                    pix.save(str(png_path))
                png_path_str = str(png_path)

            results.append(
                ProcessedPage(
                    source_doc=meta.source_doc,
                    company=meta.company,
                    fiscal_year=meta.fiscal_year,
                    quarter=meta.quarter,
                    page_num=page_num,
                    text=raw_text.strip(),
                    has_table=has_table,
                    has_chart_or_image=has_chart_or_image,
                    table_count=table_count,
                    image_count=substantial_images,
                    drawing_count=drawings_count,
                    is_visual_page=is_visual,
                    png_path=png_path_str,
                )
            )

    visual_count = sum(1 for p in results if p.is_visual_page)
    logger.info(
        "Processed %s (%s FY%d %s): %d pages total, %d visual pages flagged.",
        meta.source_doc,
        meta.company,
        meta.fiscal_year,
        meta.quarter,
        len(results),
        visual_count,
    )
    return results
