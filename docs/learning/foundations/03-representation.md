# 3. Representation, schemas, and PDF extraction

Think of the same amount in three forms. On paper it is printed as `124,300` under a specific date column. In Python it is part of a dictionary. In a database it is a numeric cell attached to other columns. The amount means the same thing if we preserve its company, period, metric and unit as we move it. How to preserve meaning across forms is the central theory of ingestion.

## Begin with what a PDF holds

A PDF describes how a page should look. It can contain text positioned precisely, drawings, and embedded images. Suppose a page lays out a table like this:

```text
                         Current period    Prior period
Total net sales                  124,300         119,575
iPhone                            69,138          69,702
```

You can infer the relationships from the alignment. A text extractor might see the heading, both amounts and the label as nearby strings. It has to recover which string belongs at which intersection. On a chart, the height of a line is information you can see even when its numerical value is absent from the printed labels. A picture of a page alone represents color and location at pixels. It does not explicitly label which pixels are the number one or the first column.

### Three ways to read a page

| Method | What it takes in | What comes back |
| --- | --- | --- |
| Extract existing text | A PDF with text objects | Strings such as `Total net sales` and `124,300`. |
| Render and use OCR | An image made of pixels | Recognized characters or words, sometimes with locations. |
| Ask a vision-language model | The image and a request in words | A generated interpretation, such as a proposed financial record. |

**PyMuPDF** is the library the project uses to open PDFs, extract text, and render selected pages as PNGs. **Rendering** makes a pixel image. This visual route uses Gemini as a vision-language model, which means it processes both image and text inputs. Text extraction is still valuable, because it supplies words that can be searched later. It is possible to use the two paths for different jobs on the same page.

## Why it works · A schema preserves structure and a validation rule checks it

A **representation** is a way of encoding information. The paper table encodes connections using layout. A program prefers each connection to be explicit, such as `fiscal_year = 2025` next to a `value` field. We can define an expected set of fields and types. That is a **schema**. It is a contract about what a record looks like.

| Layer | A question it can answer |
| --- | --- |
| Syntax | Could the program read the JSON text? Were the braces and quotes valid? |
| Schema | Does it have the required fields, and can each field be interpreted as the required type? |
| Business rules | Is `Q1` an allowed quarter? Can the reported unit be used for this metric? |
| Evidence check | Does the original page support this exact amount for this company, period and row? |

The project uses **Pydantic** to describe and validate records. It can, for instance, validate a fiscal year field and allowed quarter values in a model response. If the wrong amount from a neighboring column is a valid number, it still fits that shape. Additional rules or a source check are needed to find the mistake. This principle applies again to the model-generated SQL and to final answers. “The data passed validation” is meaningful only when you can name the rule it passed.

## Follow the transformation deliberately

Before parsing, a visual extraction might express a number as `"124,300"` with `"USD Millions"` as a separate hint. Removing the grouping comma gives `124300`. Parsing turns that text into a numeric value so it can be sorted by amount. An alias rule maps `Total net sales` to `Total Revenue` so related questions can use the same label across documents. The program adds the PDF filename and page. You can sketch the result as below.

```json
{
  "company": "Apple",
  "fiscal_year": 2025,
  "quarter": "Q1",
  "metric_name": "Total Revenue",
  "value": 124300.0,
  "unit": "USD Millions",
  "page_num": 3,
  "source_doc": "AAPL_FY25_Q1_Earnings_Release.pdf"
}
```

This is an actual record in the saved extraction. You can read it without Python, and Python can parse it. Compare it with the iPhone record in `segment_revenue`. The iPhone observation uses `segment_name` and `revenue` fields. If you discard the metric and segment labels and keep only the amounts, you lose the distinction you need for accurate answers. [Saved extraction](../../../data/processed/extractions/AAPL_FY25_Q1_Earnings_Release_p003.json)

**Normalization** here means standardizing different representations into a common form. Our `$124.3 billion` and `$124,300 million` describe one amount in two forms. The normalized amount is 124,300 with the USD Millions unit. The project can also read accounting parentheses as a negative sign. Normalization rules require context. `2.40` dollars per share has a per-share unit. Leave it in the appropriate unit when putting it alongside revenue records. Spelling normalization also requires meaning. A chart's `$233` value for a hypothetical investment and a company's total sales are different quantities even if both use dollars.

## Where is the state kept between runs?

**ETL** is the sequence extract, transform, load. Extract means obtaining the raw observations. Transform means making types, names and units usable. Load means putting the result where later programs can query it. The project writes processed vision output to a **cache**, which is a saved copy used to avoid repeating work. A cache can be faster and cheaper for the next run. If the original PDF changes but the same filename hits the cache, the stored result can be stale. A reliable design can key the cache by version or content and deliberately invalidate replaced artifacts.

The text path stores passages for search and the table path stores facts for SQL. Those representations serve different questions. Storing the raw page, normalized fact, and provenance together gives you a way to debug which transition introduced an error. If a value looks wrong, ask “was this wrong on the original page, when the model copied it, when Python changed the unit, or when SQL selected the row?” [Ingestion implementation](../02-reports-and-ingestion.md)

## Check your understanding

Suppose a model returns a valid record saying `124300 USD Millions`, with Apple, Q1, page 3, and `segment_name = "iPhone"`. Which checks might pass? How do you prove it was misread?

**Check.** JSON parsing and type validation can pass. The number, unit and period are plausible, and the page is real. Open page 3 and match the fact to the actual iPhone line under the correct date. It shows `69138` USD millions. The wrong association entered the record despite the correct format. You would fix or reject the extraction using evidence and business rules.

[Next lesson · Databases and relational thinking](04-databases.md)
