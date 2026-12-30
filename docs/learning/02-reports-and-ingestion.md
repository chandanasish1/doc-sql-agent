# 2. Earnings reports and multimodal ingestion

Start with the source document before opening the extraction code. The model sees a page, and you need to know what a careful person would read from that page. [Apple Q1 source](../../data/raw_pdfs/AAPL_FY25_Q1_Earnings_Release.pdf)

## Read one earnings release like a human

Public companies release financial information to explain how their business performed. The U.S. SEC's filing system is called EDGAR. This corpus includes rendered earnings-release exhibits for Apple and Microsoft and a standalone chart extracted from Apple's annual Form 10-K. An earnings-release exhibit can contain a headline, quotes, statements, footnotes, and comparative periods. The actual project corpus contains nine PDFs. It covers the eight company-quarter release combinations for FY2025 and the separate Apple chart. Prior-year figures also appear as comparison columns inside those releases.

**The title tells you the period.** Apple identifies this as FY2025 Q1, for the quarter ending December 28, 2024. A fiscal year is the company's accounting year. A December 2024 calendar date can therefore appear in a quarter labeled FY2025. Microsoft reports on a different fiscal calendar. Comparing companies' respective Q1s can be valid when the question asks for their fiscal quarters. A comparison of the same calendar months calls for checking the actual dates.

**The table header tells you the unit.** Page 3 of Apple's Q1 release shows amounts in millions, with different conventions for shares and per-share data. The `124,300` total is $124,300 million. Divide by 1,000 to express it as $124.3 billion. The diluted EPS of `$2.40` is in dollars per share. Treating it as `$2.40 million` would change its meaning. Parentheses around `(248)` in an accounting table commonly indicate a negative amount. A dash or blank can reflect missing, zero, or inapplicable data depending on the source, and the parser currently treats several such markers as missing.

**The row label tells you what you are measuring.** Total net sales is company revenue. iPhone is one product category. Apple also gives a geographic breakdown. Summing product categories and geographic categories together can count the same underlying sales twice. The fact that two rows are in the same unit tells you they are comparable in size. Their labels tell you whether a comparison or sum answers the question.

| Financial idea | How to reason about it |
| --- | --- |
| Revenue | Sales recognized during a period. Apple reports $124.3 billion of revenue in the Q1 example. |
| Cost of revenue and gross profit | Direct costs deducted from revenue give gross profit. `124300 − 66025 = 58275` USD millions for the Q1 statement. |
| Gross margin percentage | Gross profit divided by revenue, expressed as a percent. A report might use the phrase “gross margin” for a dollar line, so the unit matters. |
| Operating income | Gross profit after operating expenses such as research and development. It differs from operating cash flow. |
| Net income | The result after expenses, other items, and taxes. |
| Operating cash flow | Cash from operating activities over a period. Timing and noncash items can make this differ from income. |
| Balance sheet | Balances at a date, such as cash, liabilities or assets. Adding four quarter-end cash balances rarely answers a meaningful annual question. |
| Income or cash flow statement | Flows measured over an interval. Adding genuinely distinct comparable quarters can make sense for revenue or cash flow. |
| YoY and QoQ | Same quarter a year earlier and immediately previous quarter, respectively. Growth is `(new - old) / old * 100` with a usable baseline. |
| Percentage points and basis points | The gap between 20% and 25% is five percentage points, or 500 basis points. Relative growth of that percentage is 25%. |
| Standalone quarter and year-to-date | Three months of activity versus a cumulative period. Adding a six-month total to a nine-month total counts overlapping months. |

## Why read a PDF in two ways?

A PDF page can contain individually positioned text, drawings, and embedded images. Imagine a two-column table with row labels on the left and values aligned under dates on the right. A text extractor may recover the words and digits while losing the relationship between their positions. A drawn stock-performance line can carry data in its height and shape. The text layer can omit those values entirely. A scanned page can even contain no useful text layer.

- **Text extraction** reads text that the PDF stores as text. It is fast and gives searchable words. This is the input to the RAG path.
- **Rasterization** converts a page into a grid of pixels, saved here as PNG. The project uses 150 dots per inch for flagged pages. More pixels can preserve small print and increase processing and file size.
- **OCR**, optical character recognition, identifies characters in images. It can help recover text from scanned pages. Understanding which row and column a recognized number belongs to is a separate task.
- **Vision-language extraction** gives a model both the image and instructions. The model can use layout, chart shapes, and nearby labels to emit a structured record. It can also guess, omit a row, or confuse a prior-year column with the current one.

PyMuPDF is the library that opens each PDF, extracts text, looks for tables and drawings, and renders selected pages. `process_pdf()` infers company, year, and quarter hints from the filename. For each page, it checks `find_tables()`, uses a numeric-line heuristic for borderless tables, and examines image size and drawing counts for chart candidates. It attaches metadata and a one-based page number. These are **heuristics**, practical signals that can produce false positives or false negatives. The manifest shows 76 pages and 56 flagged visual pages. [Page processor](../../src/ingestion/pdf_processor.py) · [Manifest](../../data/processed/pages_manifest.json)

## Follow one page through the data pipeline

| Step | Input | Output |
| --- | --- | --- |
| Read with PyMuPDF | Apple Q1 PDF, third page | Page text, page metadata and visual/table signals. |
| Render | PDF page and 150-DPI setting | A PNG path stored on the page record. |
| Ask Gemini | PNG bytes, extraction instructions, up to 6,000 characters of reference text | JSON with possible metrics, segments, chart points, and notes. |
| Validate | JSON returned by Gemini | Pydantic objects with named fields, constrained period types, and expected value types. |
| Normalize | Raw strings, hints, and page metadata | SQL-ready rows with numeric values, standardized units, names, source and page. |
| Cache | The normalized page result | A JSON file such as `AAPL_FY25_Q1_Earnings_Release_p003.json`. |
| Load | Cached or newly extracted page results | Upserted PostgreSQL records. The text path independently builds searchable chunks. |

`google-genai` is the runtime Python SDK used for this vision call. The code sends an image part plus the text prompt to Gemini, supplies `PageExtractionPayload` as the response schema, and parses the returned JSON. `Tenacity` wraps the call with bounded retries and exponential waiting on exceptions. The extractor also spaces VLM calls based on the configured rate limit. A step can give up after repeated provider failures while the pipeline receives a page result containing an error message. [VLM extractor](../../src/ingestion/vlm_extractor.py)

Normalizing is what makes data from different pages usable as one table. Here are the transformations to recognize in the code:

| Input | Normalized example |
| --- | --- |
| `Total net sales` | `Total Revenue` |
| `124.3` with a USD billions hint | `124300.0` with `USD Millions` |
| `(248)` with USD millions | `-248.0` with `USD Millions` |
| `2.40` with a per-share hint | `2.4` with `USD` |
| `375` basis points | `3.75` with `%` |
| `15,150,865` shares in thousands | `15150.865` with `Shares Millions` before presentation rounding |

The extractor's **raw schema** preserves strings such as `(248)`. The **normalized schema** contains floats and provenance. Page identity supplies the source PDF and page, while the model-derived period can differ from the filename so the prior-year comparison remains usable. The code does not perform currency conversion when it standardizes unit strings. The present data is scoped to these companies and reported units.

## Charts, caches, and confidence in source data

The Apple chart represents growth of a hypothetical starting investment, with separate series for Apple and two indexes. The cache has 18 observations, three series at six dates. Series names are appended to chart titles so records for the same date remain distinguishable. Endpoints inferred from line heights have visual reading uncertainty. Treat the stored endpoints as chart estimates until verified against original series values. A calculation on those inputs can be perfectly reproducible and still inherit measurement uncertainty. [Chart PDF](../../data/raw_pdfs/AAPL_FY25_10K_Performance_Chart.pdf) · [Chart cache](../../data/processed/extractions/AAPL_FY25_10K_Performance_Chart_p001.json)

A **cache** stores past work for reuse. The extraction filename is based on the source stem and page. This saves repeated model calls when you rebuild. If source bytes or model settings change, the file can still look like a cache hit. `--force-reextract` requests new vision results. `--skip-vlm` loads saved extraction JSON files without calling Gemini. The full pipeline normally recreates the Qdrant collection during vector indexing. Treat a full reindex as a data-changing operation. The capstone lets you study the artifacts without doing one. [ETL orchestration](../../src/ingestion/run_pipeline.py)

One important example of an ingestion decision is Apple's Q2 revenue. The headline cache has `95400` USD millions. The statement cache has `95359`, which is more precise. The loader's deduplication uses last value for a matching key in the batch. That gives the statement number for this pair in the saved ordering. An explicit precedence rule based on document section and precision would be easier to defend than relying on order. Keep conflicting original observations if someone needs to audit the result.

## Practice

Open page 3. Locate total net sales, the iPhone line, diluted EPS, and the two date columns. Then open the matching extraction JSON. For each item, explain which table it goes into and what a future query must filter on. Calculate gross profit from revenue and cost. State why you'll keep a `page_num`, `source_doc`, period, metric, and unit with the result.

**Worked answer.** Total revenue and EPS go into `financial_metrics`, and iPhone revenue into `segment_revenue`. Q1 FY2025 is distinguished from Q1 FY2024 even though both appear on the same page. Units distinguish millions of dollars from dollars per share. The total minus the cost is `58275` USD millions. The link to the filing lets a reader verify the number and its row and column in context.

[Next chapter: Databases and SQL](03-databases-and-sql.md)
