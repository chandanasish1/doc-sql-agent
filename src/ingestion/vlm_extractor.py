"""VLM structured extractor: sends table/chart PNGs to Gemini with Pydantic JSON schema."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import Settings, get_settings
from src.ingestion.pdf_processor import ProcessedPage

logger = logging.getLogger(__name__)


class RawFinancialMetric(BaseModel):
    """Single KPI/line-item extracted from a financial statement table."""

    company: Literal["Apple", "Microsoft"] | str
    fiscal_year: int = Field(ge=2020, le=2035)
    quarter: Literal["Q1", "Q2", "Q3", "Q4", "FY"]
    metric_name: str = Field(description="Canonical concise metric name, e.g. 'Total Revenue', 'Net Income', 'Diluted EPS', 'Gross Margin', 'Operating Income', 'R&D Expense', 'Operating Cash Flow'.")
    raw_value: str = Field(description="Exact numeric string shown in table, e.g. '94,930', '(1,240)', '1.64', '46.2%'.")
    unit_hint: str = Field(description="Unit as shown in table header/row, e.g. 'USD Millions', 'USD Billions', 'USD', '%', 'Shares Thousands', 'Shares Millions'.")
    period_label: str = Field(default="", description="Column label e.g. 'Three Months Ended Dec 28, 2024' or 'FY25 Q1'.")


class RawSegmentRevenue(BaseModel):
    """Single product/business-segment revenue row."""

    company: Literal["Apple", "Microsoft"] | str
    fiscal_year: int = Field(ge=2020, le=2035)
    quarter: Literal["Q1", "Q2", "Q3", "Q4", "FY"]
    segment_name: str = Field(description="Exact segment/product line name, e.g. 'iPhone', 'Services', 'Intelligent Cloud', 'Azure and other cloud services'.")
    raw_revenue: str = Field(description="Exact revenue figure from table.")
    unit_hint: str = Field(description="Unit as shown, e.g. 'USD Millions', 'USD Billions'.")
    yoy_growth_pct: float | None = Field(default=None, description="YoY % change as float (e.g. 12.5 for +12.5%, -3.2 for -3.2%) if explicitly printed.")


class RawChartDatapoint(BaseModel):
    """Single bar/line/point read directly from a chart or visual infographic."""

    company: Literal["Apple", "Microsoft"] | str
    fiscal_year: int = Field(ge=2020, le=2035)
    quarter: Literal["Q1", "Q2", "Q3", "Q4", "FY"]
    chart_title: str
    x_label: str
    raw_y_value: str
    unit_hint: str


class PageExtractionPayload(BaseModel):
    """Strict Pydantic schema returned by Gemini VLM for each visual page."""

    financial_metrics: list[RawFinancialMetric] = Field(default_factory=list)
    segment_revenue: list[RawSegmentRevenue] = Field(default_factory=list)
    chart_datapoints: list[RawChartDatapoint] = Field(default_factory=list)
    notes: str = Field(default="", description="Any extraction caveats or footnote warnings.")


class NormalizedFinancialMetric(BaseModel):
    company: str
    fiscal_year: int
    quarter: str
    metric_name: str
    value: float
    unit: str
    page_num: int
    source_doc: str

    @field_validator("metric_name")
    @classmethod
    def clean_metric(cls, v: str) -> str:
        return canonicalize_metric_name(v)


class NormalizedSegmentRevenue(BaseModel):
    company: str
    fiscal_year: int
    quarter: str
    segment_name: str
    revenue: float
    yoy_growth_pct: float | None = None
    page_num: int
    source_doc: str


class NormalizedChartDatapoint(BaseModel):
    company: str
    fiscal_year: int
    quarter: str
    chart_title: str
    x_label: str
    y_value: float
    unit: str
    page_num: int
    source_doc: str


class NormalizedPageResult(BaseModel):
    source_doc: str
    page_num: int
    financial_metrics: list[NormalizedFinancialMetric] = Field(default_factory=list)
    segment_revenue: list[NormalizedSegmentRevenue] = Field(default_factory=list)
    chart_datapoints: list[NormalizedChartDatapoint] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


# Canonical alias mapping to prevent metric-name fragmentation in Text-to-SQL
_METRIC_ALIASES: dict[str, str] = {
    "total net sales": "Total Revenue",
    "net sales": "Total Revenue",
    "total revenue": "Total Revenue",
    "revenue": "Total Revenue",
    "revenues": "Total Revenue",
    "cost of sales": "Cost of Revenue",
    "total cost of sales": "Cost of Revenue",
    "cost of revenue": "Cost of Revenue",
    "total cost of revenue": "Cost of Revenue",
    "gross margin": "Gross Profit",
    "gross profit": "Gross Profit",
    "operating income": "Operating Income",
    "income from operations": "Operating Income",
    "net income": "Net Income",
    "earnings per share diluted": "Diluted EPS",
    "diluted earnings per share": "Diluted EPS",
    "diluted eps": "Diluted EPS",
    "earnings per share basic": "Basic EPS",
    "basic earnings per share": "Basic EPS",
    "basic eps": "Basic EPS",
    "research and development": "R&D Expense",
    "research and development expense": "R&D Expense",
    "r&d": "R&D Expense",
    "selling, general and administrative": "SG&A Expense",
    "sales and marketing": "Sales & Marketing Expense",
    "general and administrative": "G&A Expense",
    "cash generated by operating activities": "Operating Cash Flow",
    "net cash provided by operating activities": "Operating Cash Flow",
    "operating cash flow": "Operating Cash Flow",
    "cash and cash equivalents": "Cash and Cash Equivalents",
    "total assets": "Total Assets",
    "total liabilities": "Total Liabilities",
    "total shareholders equity": "Total Stockholders Equity",
    "total stockholders equity": "Total Stockholders Equity",
    "total stockholders' equity": "Total Stockholders Equity",
    "total shareholders' equity": "Total Stockholders Equity",
    "gross margin %": "Gross Margin Pct",
    "gross margin percentage": "Gross Margin Pct",
    "operating margin %": "Operating Margin Pct",
    "operating margin": "Operating Margin Pct",
    "net margin %": "Net Margin Pct",
}


def canonicalize_metric_name(name: str) -> str:
    """Map company-specific wording to canonical metric names (e.g. 'Total net sales' -> 'Total Revenue')."""
    cleaned = re.sub(r"\s+", " ", name.strip())
    key = cleaned.lower().rstrip(":")
    return _METRIC_ALIASES.get(key, cleaned)


def parse_numeric_value(raw: str) -> float | None:
    """Strip currency symbols/commas and convert accounting parentheses like (1,234) -> -1234.0."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s in {"-", "—", "–", "N/A", "n/a", "nil", "NM", "nm"}:
        return None

    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()
    elif s.startswith("-") or s.startswith("−"):
        negative = True
        s = s[1:].strip()

    # Remove currency symbols, percent signs, commas, footnote superscript markers, and spaces
    s = re.sub(r"[$€£₹,%\s]", "", s)
    # Strip trailing non-digit unit words like 'B', 'M', 'bn', 'mn'
    s = re.sub(r"(?i)(billion|million|thousand|bn|mn|b|m|k)$", "", s)

    match = re.search(r"\d+(?:\.\d+)?", s)
    if not match:
        return None
    val = float(match.group(0))
    return -val if negative else val


def normalize_unit_and_value(value: float, unit_hint: str, raw_text: str = "") -> tuple[float, str]:
    """Normalize monetary figures to USD Millions, preserving EPS (USD), %, and share counts."""
    hint = (unit_hint or "").strip().lower()
    raw_low = (raw_text or "").strip().lower()

    if "%" in hint or "%" in raw_low or "percent" in hint or "bps" in hint:
        if "bps" in hint:
            return round(value / 100.0, 4), "%"
        return round(value, 4), "%"

    if "per share" in hint or "eps" in hint or hint in {"usd", "$", "dollars"}:
        return round(value, 4), "USD"

    if "share" in hint:
        if "thousand" in hint:
            return round(value / 1000.0, 4), "Shares Millions"
        if "billion" in hint:
            return round(value * 1000.0, 4), "Shares Millions"
        return round(value, 4), "Shares Millions"

    if "billion" in hint or raw_low.endswith("b") or raw_low.endswith("bn"):
        return round(value * 1000.0, 4), "USD Millions"

    if "thousand" in hint:
        return round(value / 1000.0, 4), "USD Millions"

    # Default monetary figures to USD Millions (both AAPL and MSFT report statements in millions)
    if any(k in hint for k in ("million", "usd", "$", "mn")) or hint == "":
        return round(value, 4), "USD Millions"

    return round(value, 4), unit_hint.strip()


def _build_extraction_prompt(page: ProcessedPage) -> str:
    return f"""You are a meticulous financial document extraction engine.
Extract ONLY the figures actually printed on this PDF page for the company **{page.company}** (document: `{page.source_doc}`, fiscal year hint: FY{page.fiscal_year}, quarter hint: {page.quarter}, page {page.page_num}).

RULES:
1. Extract **standalone quarterly** values (e.g. "Three Months Ended ...") tagged with the corresponding fiscal_year and quarter (Q1/Q2/Q3/Q4), and extract **full-year / annual** values (e.g. "Twelve Months Ended ..." or "FY25") tagged with quarter='FY'. Skip cumulative six-month and nine-month columns. Their period end can coincide with Q2 or Q3, but their totals do not describe one quarter.
2. For prior-year comparison columns (e.g. Three Months Ended Dec 30, 2023 -> FY2024 Q1), tag them with their **actual** fiscal_year (e.g. 2024) — Apple's fiscal year ends late September, Microsoft's ends June 30.
3. Put top-level income statement, balance sheet, and cash flow line items in `financial_metrics` (e.g., Total Revenue, Cost of Revenue, Gross Profit, Operating Income, Net Income, Diluted EPS, Operating Cash Flow, R&D Expense, Cash and Cash Equivalents, Total Assets, Total Liabilities, Total Stockholders Equity).
4. Put **product/business segment revenue** rows (e.g., Apple: iPhone, Mac, iPad, Wearables, Home and Accessories, Services; Geographic: Americas, Europe, Greater China, Japan, Rest of Asia Pacific; Microsoft: Productivity and Business Processes, Intelligent Cloud, More Personal Computing, Azure, Office/Microsoft 365, etc.) into `segment_revenue`. Include `yoy_growth_pct` ONLY if explicitly shown.
5. Put visual **bar charts, line charts, or callout KPI graphics** into `chart_datapoints` with exact `chart_title`, `x_label`, `raw_y_value`, and `unit_hint`. For multi-series charts (multiple lines or grouped bars sharing the same x-axis date), ALWAYS append the series name to `chart_title` (e.g. `"5-Year Cumulative Total Return — S&P 500 Index"`) so every series remains distinguishable and unique!
6. Pay strict attention to table headers such as "(In millions, except per share amounts)" vs "(In thousands)"! Report `unit_hint` faithfully (e.g. "USD Millions", "USD Billions", "USD" for EPS, "Shares Thousands", "%").
7. Preserve exact printed digits and negative parentheses like `(1,234)`. Never invent, estimate, or calculate numbers not visibly printed.
8. In GAAP/non-GAAP reconciliation tables, keep the ordinary metric name for the 'As Reported (GAAP)' column. Prefix metric names from the 'As Adjusted (Non-GAAP)' column with 'Non-GAAP ' (for example, 'Non-GAAP Diluted EPS'). Skip the adjustment column. Include both the reporting period and accounting basis in period_label when present.

Reference layout text extracted by PyMuPDF (verify visually against the attached PNG image):
```text
{page.text[:6000]}
```
"""


def _normalize_payload(page: ProcessedPage, payload: PageExtractionPayload) -> NormalizedPageResult:
    """Validate, convert, and normalize VLM JSON payload into clean SQL-ready records."""
    metrics: list[NormalizedFinancialMetric] = []
    segments: list[NormalizedSegmentRevenue] = []
    charts: list[NormalizedChartDatapoint] = []
    errors: list[str] = []

    for m in payload.financial_metrics:
        num = parse_numeric_value(m.raw_value)
        if num is None:
            errors.append(f"Skipped metric '{m.metric_name}': unparseable value '{m.raw_value}'")
            continue
        val, unit = normalize_unit_and_value(num, m.unit_hint, m.raw_value)
        # Skip Gross Margin if it's obviously a % accidentally mapped to Gross Profit
        metric_name = canonicalize_metric_name(m.metric_name)
        if metric_name == "Gross Profit" and unit == "%":
            metric_name = "Gross Margin Pct"
        metrics.append(
            NormalizedFinancialMetric(
                company=page.company if page.company != "Unknown" else m.company,
                fiscal_year=m.fiscal_year,
                quarter=m.quarter,
                metric_name=metric_name,
                value=val,
                unit=unit,
                page_num=page.page_num,
                source_doc=page.source_doc,
            )
        )

    for s in payload.segment_revenue:
        num = parse_numeric_value(s.raw_revenue)
        if num is None:
            errors.append(f"Skipped segment '{s.segment_name}': unparseable value '{s.raw_revenue}'")
            continue
        val, unit = normalize_unit_and_value(num, s.unit_hint, s.raw_revenue)
        if unit != "USD Millions":
            errors.append(
                f"Skipped segment '{s.segment_name}': non-monetary unit '{unit}' from '{s.unit_hint}'"
            )
            continue
        segments.append(
            NormalizedSegmentRevenue(
                company=page.company if page.company != "Unknown" else s.company,
                fiscal_year=s.fiscal_year,
                quarter=s.quarter,
                segment_name=s.segment_name.strip(),
                revenue=val,
                yoy_growth_pct=s.yoy_growth_pct,
                page_num=page.page_num,
                source_doc=page.source_doc,
            )
        )

    for c in payload.chart_datapoints:
        num = parse_numeric_value(c.raw_y_value)
        if num is None:
            errors.append(f"Skipped chart point '{c.chart_title}/{c.x_label}': unparseable '{c.raw_y_value}'")
            continue
        val, unit = normalize_unit_and_value(num, c.unit_hint, c.raw_y_value)
        charts.append(
            NormalizedChartDatapoint(
                company=page.company if page.company != "Unknown" else c.company,
                fiscal_year=c.fiscal_year,
                quarter=c.quarter,
                chart_title=c.chart_title.strip(),
                x_label=c.x_label.strip(),
                y_value=val,
                unit=unit,
                page_num=page.page_num,
                source_doc=page.source_doc,
            )
        )

    return NormalizedPageResult(
        source_doc=page.source_doc,
        page_num=page.page_num,
        financial_metrics=metrics,
        segment_revenue=segments,
        chart_datapoints=charts,
        errors=errors,
    )


class VLMExtractor:
    """Gemini VLM extractor with structured Pydantic outputs and disk caching."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        if not self.settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in .env before running VLM extraction."
            )
        self.client = genai.Client(api_key=self.settings.gemini_api_key)
        self.model = self.settings.effective_gemini_model("primary")
        self._min_interval_sec = 60.0 / max(1, self.settings.gemini_rpm_limit)
        self._last_call_ts = 0.0
        self._rate_lock = threading.Lock()

    def _wait_for_rate_limit(self) -> None:
        with self._rate_lock:
            now = time.monotonic()
            wait = self._min_interval_sec - (now - self._last_call_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=4, min=5, max=65),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _call_gemini(self, png_bytes: bytes, prompt: str) -> PageExtractionPayload:
        self._wait_for_rate_limit()
        response = self.client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=PageExtractionPayload,
                temperature=0.0,
            ),
        )
        raw_text = response.text or "{}"
        return PageExtractionPayload.model_validate_json(raw_text)

    def extract_page(
        self,
        page: ProcessedPage,
        cache_dir: Path | None = None,
        force: bool = False,
    ) -> NormalizedPageResult:
        """Extract structured metrics, segments, and chart datapoints from one visual page."""
        if not page.png_path or not Path(page.png_path).exists():
            return NormalizedPageResult(
                source_doc=page.source_doc,
                page_num=page.page_num,
                errors=[f"PNG missing for {page.source_doc} p{page.page_num}"],
            )

        out_dir = cache_dir or self.settings.extractions_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_file = out_dir / f"{Path(page.source_doc).stem}_p{page.page_num:03d}.json"

        if cache_file.exists() and not force:
            logger.debug("Loaded cached VLM extraction: %s", cache_file.name)
            return NormalizedPageResult.model_validate_json(cache_file.read_text(encoding="utf-8"))

        png_bytes = Path(page.png_path).read_bytes()
        prompt = _build_extraction_prompt(page)
        try:
            payload = self._call_gemini(png_bytes, prompt)
            normalized = _normalize_payload(page, payload)
        except Exception as exc:
            logger.error("VLM extraction failed on %s p%d: %s", page.source_doc, page.page_num, exc)
            return NormalizedPageResult(
                source_doc=page.source_doc,
                page_num=page.page_num,
                errors=[f"VLM call failed: {exc}"],
            )

        cache_file.write_text(normalized.model_dump_json(indent=2), encoding="utf-8")
        logger.info(
            "VLM extracted %s p%d -> %d metrics, %d segments, %d chart points (%d warnings).",
            page.source_doc,
            page.page_num,
            len(normalized.financial_metrics),
            len(normalized.segment_revenue),
            len(normalized.chart_datapoints),
            len(normalized.errors),
        )
        return normalized
