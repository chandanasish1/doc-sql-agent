"""CLI runner for the offline multimodal ETL pipeline.

Usage:
    python -m src.ingestion.run_pipeline
    python -m src.ingestion.run_pipeline --skip-vlm
    python -m src.ingestion.run_pipeline --skip-vectors --max-visual-pages 15
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.config import get_settings
from src.ingestion.pdf_processor import ProcessedPage, process_pdf
from src.ingestion.sql_loader import load_extractions_to_postgres
from src.ingestion.vector_indexer import index_chunks
from src.ingestion.vlm_extractor import NormalizedPageResult, VLMExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)


def _prioritize_visual_pages(pages: list[ProcessedPage], max_per_doc: int | None) -> list[ProcessedPage]:
    """Keep all visual pages up to cap, prioritizing pages containing tables/charts and key statements."""
    visuals = [p for p in pages if p.is_visual_page]
    if max_per_doc is None or len(visuals) <= max_per_doc:
        return visuals

    key_terms = (
        "statements of operations",
        "income statements",
        "balance sheet",
        "cash flows",
        "segment",
        "disaggregated",
        "revenue by",
        "operating income",
    )

    def _score(p: ProcessedPage) -> tuple[int, int, int, int]:
        low = p.text.lower()
        has_key = int(any(t in low for t in key_terms))
        return (has_key, int(p.has_chart_or_image), p.table_count, -p.page_num)

    ranked = sorted(visuals, key=_score, reverse=True)
    return sorted(ranked[:max_per_doc], key=lambda p: p.page_num)


def run_etl(
    skip_vlm: bool = False,
    skip_sql: bool = False,
    skip_vectors: bool = False,
    force_reextract: bool = False,
    max_visual_pages: int | None = None,
) -> None:
    """Execute end-to-end multimodal ingestion."""
    settings = get_settings()
    pdf_files = sorted(settings.raw_pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {settings.raw_pdf_dir.resolve()}")

    logger.info("Found %d PDF files in %s", len(pdf_files), settings.raw_pdf_dir)
    all_pages: list[ProcessedPage] = []
    selected_visuals: list[ProcessedPage] = []

    for pdf in pdf_files:
        pages = process_pdf(pdf, pages_output_dir=settings.pages_dir, dpi=150)
        all_pages.extend(pages)
        selected_visuals.extend(_prioritize_visual_pages(pages, max_visual_pages))

    # Persist processed page metadata for inspection / naive baseline comparison
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    pages_manifest = settings.processed_dir / "pages_manifest.json"
    pages_manifest.write_text(
        json.dumps([p.model_dump() for p in all_pages], indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Total pages: %d | Visual pages selected for VLM: %d",
        len(all_pages),
        len(selected_visuals),
    )

    extraction_results: list[NormalizedPageResult] = []
    if not skip_vlm:
        extractor = VLMExtractor(settings)
        for vp in selected_visuals:
            extraction_results.append(
                extractor.extract_page(vp, cache_dir=settings.extractions_dir, force=force_reextract)
            )
    else:
        # Load any previously cached JSON extractions
        for cf in sorted(settings.extractions_dir.glob("*.json")):
            extraction_results.append(NormalizedPageResult.model_validate_json(cf.read_text(encoding="utf-8")))
        logger.info("Skipped VLM calls; loaded %d cached extraction JSON files.", len(extraction_results))

    if not skip_sql and extraction_results:
        counts = load_extractions_to_postgres(extraction_results)
        logger.info("SQL load complete: %s", counts)
    elif not skip_sql:
        logger.warning("No extraction rows to load into PostgreSQL (run without --skip-vlm once GEMINI_API_KEY is set).")

    if not skip_vectors:
        idx_stats = index_chunks(all_pages, settings=settings, recreate_collection=True)
        logger.info("Vector + BM25 indexing complete: %s", idx_stats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline multimodal ETL pipeline.")
    parser.add_argument("--skip-vlm", action="store_true", help="Reuse cached VLM JSON instead of calling Gemini.")
    parser.add_argument("--skip-sql", action="store_true", help="Skip loading into PostgreSQL.")
    parser.add_argument("--skip-vectors", action="store_true", help="Skip Qdrant + BM25 indexing.")
    parser.add_argument("--force-reextract", action="store_true", help="Ignore cached VLM JSON and re-extract.")
    parser.add_argument(
        "--max-visual-pages",
        type=int,
        default=None,
        help="Optional cap on visual pages per PDF sent to VLM (useful for large 10-Q/10-K filings).",
    )
    args = parser.parse_args()
    run_etl(
        skip_vlm=args.skip_vlm,
        skip_sql=args.skip_sql,
        skip_vectors=args.skip_vectors,
        force_reextract=args.force_reextract,
        max_visual_pages=args.max_visual_pages,
    )


if __name__ == "__main__":
    main()
