"""Idempotent PostgreSQL UPSERT loader for VLM-extracted financial tables."""

from __future__ import annotations

import logging
from typing import Iterable

from sqlalchemy import Engine, text

from src.db import ensure_schema, get_admin_engine
from src.ingestion.vlm_extractor import NormalizedPageResult

logger = logging.getLogger(__name__)

_UPSERT_METRICS = text("""
INSERT INTO financial_metrics (company, fiscal_year, quarter, metric_name, value, unit, page_num, source_doc)
VALUES (:company, :fiscal_year, :quarter, :metric_name, :value, :unit, :page_num, :source_doc)
ON CONFLICT (company, fiscal_year, quarter, metric_name, unit, source_doc)
DO UPDATE SET
    value = EXCLUDED.value,
    page_num = EXCLUDED.page_num,
    created_at = NOW();
""")

_UPSERT_SEGMENTS = text("""
INSERT INTO segment_revenue (company, fiscal_year, quarter, segment_name, revenue, yoy_growth_pct, page_num, source_doc)
VALUES (:company, :fiscal_year, :quarter, :segment_name, :revenue, :yoy_growth_pct, :page_num, :source_doc)
ON CONFLICT (company, fiscal_year, quarter, segment_name, source_doc)
DO UPDATE SET
    revenue = EXCLUDED.revenue,
    yoy_growth_pct = EXCLUDED.yoy_growth_pct,
    page_num = EXCLUDED.page_num,
    created_at = NOW();
""")

_UPSERT_CHARTS = text("""
INSERT INTO chart_datapoints (company, fiscal_year, quarter, chart_title, x_label, y_value, unit, page_num, source_doc)
VALUES (:company, :fiscal_year, :quarter, :chart_title, :x_label, :y_value, :unit, :page_num, :source_doc)
ON CONFLICT (company, fiscal_year, quarter, chart_title, x_label, unit, source_doc)
DO UPDATE SET
    y_value = EXCLUDED.y_value,
    page_num = EXCLUDED.page_num,
    created_at = NOW();
""")


def load_extractions_to_postgres(
    results: Iterable[NormalizedPageResult],
    engine: Engine | None = None,
    init_schema: bool = True,
) -> dict[str, int]:
    """Upsert normalized financial rows into PostgreSQL idempotently."""
    eng = engine or get_admin_engine()
    if init_schema:
        ensure_schema(eng)

    # Deduplicate within batch so Postgres ON CONFLICT never hits duplicate keys in one statement
    metrics_map: dict[tuple, dict] = {}
    segments_map: dict[tuple, dict] = {}
    charts_map: dict[tuple, dict] = {}

    for res in results:
        for m in res.financial_metrics:
            key = (m.company, m.fiscal_year, m.quarter, m.metric_name, m.unit, m.source_doc)
            metrics_map[key] = m.model_dump()
        for s in res.segment_revenue:
            key = (s.company, s.fiscal_year, s.quarter, s.segment_name, s.source_doc)
            segments_map[key] = s.model_dump()
        for c in res.chart_datapoints:
            key = (c.company, c.fiscal_year, c.quarter, c.chart_title, c.x_label, c.unit, c.source_doc)
            charts_map[key] = c.model_dump()

    with eng.begin() as conn:
        if metrics_map:
            conn.execute(_UPSERT_METRICS, list(metrics_map.values()))
        if segments_map:
            conn.execute(_UPSERT_SEGMENTS, list(segments_map.values()))
        if charts_map:
            conn.execute(_UPSERT_CHARTS, list(charts_map.values()))

    counts = {
        "financial_metrics": len(metrics_map),
        "segment_revenue": len(segments_map),
        "chart_datapoints": len(charts_map),
    }
    logger.info("Upserted into PostgreSQL: %s", counts)
    return counts
