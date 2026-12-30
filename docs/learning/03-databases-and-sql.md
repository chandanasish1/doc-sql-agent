# 3. Databases, PostgreSQL, and SQL

Start with four facts on paper:

| Company | Fiscal year | Quarter | Metric | Value | Unit |
| --- | ---: | --- | --- | ---: | --- |
| Apple | 2025 | Q1 | Total Revenue | 124300 | USD Millions |
| Apple | 2025 | Q2 | Total Revenue | 95359 | USD Millions |
| Apple | 2025 | Q3 | Total Revenue | 94036 | USD Millions |
| Apple | 2025 | Q4 | Total Revenue | 102466 | USD Millions |

You could find the largest by scanning your paper. A database does the scan and comparison for a program. Once you include two companies, prior-year comparisons, segments, and many different metrics, telling the database exactly which rows belong in the comparison becomes far more important than finding the maximum.

## The pieces of a database interaction

A **database server** stores and manages data. PostgreSQL runs as its own service in this system. A client connects using a hostname, port, database name, user and password. The **driver**, psycopg, speaks PostgreSQL's network protocol from Python. **SQLAlchemy** creates and manages connections, pools, transactions and executable SQL for the data paths. Your graph calls a Python tool. The tool issues a SQL string through SQLAlchemy. PostgreSQL parses, plans and runs the statement and sends records back. The driver and SQLAlchemy expose those records to Python.

```text
Plain English question → Gemini or Ollama → proposed SQL text
    → Python validation → SQLAlchemy → psycopg → PostgreSQL
    ← formatted rows   ← Python rows  ← database results
```

A **connection pool** keeps reusable live connections. It saves connection setup work and limits how many sessions a workload can open. SQLAlchemy manages pools for the read and ingestion paths. The API's asynchronous checkpointer uses a separate psycopg pool. A **DSN** describes where and how to connect. `src/db.py` builds the database-facing parts of this layer and `src/config.py` exposes different DSNs by role and client. [DB connection code](../../src/db.py) · [DSN settings](../../src/config.py)

## Read the highest-quarter query one line at a time

```sql
SELECT quarter, value, unit, source_doc, page_num
FROM financial_metrics
WHERE company = 'Apple'
  AND fiscal_year = 2025
  AND quarter IN ('Q1', 'Q2', 'Q3', 'Q4')
  AND metric_name = 'Total Revenue'
  AND unit = 'USD Millions'
ORDER BY value DESC
LIMIT 1
```

1. `FROM financial_metrics` chooses the collection of company-level facts.
2. `WHERE` describes which rows survive. `AND` requires every condition. `IN` allows one value from a set. `FY` is the whole year, so it stays outside the quarterly comparison.
3. `SELECT` chooses what fields you want returned. `source_doc` and `page_num` keep the answer auditable.
4. `ORDER BY value DESC` puts the largest value first. `LIMIT 1` picks the first result. If several quarters tie and you need to report all winners, design the query to preserve ties.

This is **declarative** programming. The statement says which result you want. The database chooses the execution strategy. A given result is reproducible with fixed data, query semantics, and suitable ordering. A valid query can implement the wrong question. `segment_revenue` ordered by its `revenue` field is a perfectly executable way to find the largest segment or category row. It won't answer which quarter had the highest company-wide revenue.

## Aggregates, joins, and time comparisons

An **aggregate** collapses several rows into a value. `COUNT(*)` counts rows, `MAX(value)` finds the largest value, and `SUM(value)` adds them. `GROUP BY` separates rows into groups and aggregates each group. The output of `MAX(value)` alone does not identify the winning quarter or the source page. That's why the highest-quarter query orders records and returns a complete row. An aggregate over several filings may need all contributing source references. For PostgreSQL you can collect them using an array aggregate. Bundle filename and page as a pair to preserve their correspondence.

There is a subtle difference between these two questions:

- *What was Apple's reported annual revenue?* Select the `FY` row for the company, metric, unit and year.
- *What do Apple's four standalone quarters add to?* Filter for Q1–Q4 and sum the quarter rows after checking for duplicates. Their cached figures add to `416161` USD millions. Adding the `FY` row too counts the year twice.

A **join** pairs related rows. A category row and a total revenue row from the same company and period can be joined to calculate category share. Use company, year and quarter as part of the join. If there are duplicates per period, the join can multiply rows. Check the grain, which means what each row represents, before adding values. A **CTE**, declared using `WITH`, names an intermediate result and can make two-step calculations easier to review.

```sql
WITH q1 AS (
    SELECT value AS revenue
    FROM financial_metrics
    WHERE company = 'Apple' AND fiscal_year = 2025 AND quarter = 'Q1'
      AND metric_name = 'Total Revenue' AND unit = 'USD Millions'
), q2 AS (
    SELECT value AS revenue
    FROM financial_metrics
    WHERE company = 'Apple' AND fiscal_year = 2025 AND quarter = 'Q2'
      AND metric_name = 'Total Revenue' AND unit = 'USD Millions'
)
SELECT 100.0 * (q2.revenue - q1.revenue) / NULLIF(q1.revenue, 0) AS qoq_percent
FROM q1 CROSS JOIN q2
```

This teaching query assumes one selected row per quarter. `CROSS JOIN` creates pairs, so one Q1 row and one Q2 row produce one pair. `NULLIF(x, 0)` yields `NULL` for a zero denominator. A missing result and a zero percent change have different meanings. For the four cached values above, the Q1-to-Q2 change is about `-23.28%`. For repeated QoQ over many periods, a window function such as `LAG` can read the previous row in an explicitly ordered company group. Review whether the previous available row is the previous calendar or fiscal quarter when there are gaps.

## Tables, keys, indexes, and transactions

| Project table | Grain | Fields that identify the observation |
| --- | --- | --- |
| `financial_metrics` | One named company metric for a period, unit and source document | Company, fiscal year, quarter, metric, unit and source. |
| `segment_revenue` | Revenue for one segment, geography or product category for a period and source | Company, fiscal year, quarter, segment and source. |
| `chart_datapoints` | One plotted observation at a series/date position | Company, fiscal year, quarter, series title, x label, unit and source. |

Each table has an `id` as a **primary key**, which identifies a database row. It also has a meaningful composite `UNIQUE` constraint, which identifies the fact within that source document. If the loader sees the same key twice, an **upsert** can update the existing record. The document field deliberately matters. If two reports state the same period's revenue, the key can keep both source observations. To compute one total over both records, you first need a rule for which observation represents the fact.

A database **index** gives the server another way to locate rows. Think of a textbook index that lists pages for a topic. A composite index across company, fiscal year and quarter helps recurring filters on those fields. The database planner chooses whether to use it based on a cost estimate. Indexes take space and have to be maintained when rows change. Indexes in PostgreSQL organize table lookups. The Qdrant and BM25 indexes in chapter 5 support ranked document search.

A **transaction** groups operations into a unit that can commit or roll back. The loader prepares deduplicated batches, then writes the three tables inside a transaction. If one write fails, that transaction can roll back instead of persisting only the earlier writes. The index build is a different job across Qdrant and a file. It shares no transaction with the PostgreSQL load. A failed full ingestion can therefore leave the stores at different stages. [Database schema](../../sql/init.sql) · [Loader](../../src/ingestion/sql_loader.py)

`DOUBLE PRECISION` in the current schema is binary floating-point. Values such as these whole millions fit well, while arbitrary decimal fractions may be approximate. For workflows requiring exact decimal units, PostgreSQL `NUMERIC` and Python `Decimal` are options. Decide how much precision comes from the original report before choosing display rounding. An unlabelled chart estimate cannot become exact just by storing extra digits.

## Why give a model the schema?

The model receives the tables, columns, real metric and period labels, row counts, and samples. SQL needs exact names. If one company reports “net sales” and another reports “revenue,” normalization and real distinct values help the model choose the right string. Live introspection also costs database calls on the query path. A cached schema snapshot can be faster, with a mechanism needed to refresh it when the dataset changes.

Model-generated SQL is untrusted input. The project checks for one `SELECT` or `WITH`-leading statement and screens certain disallowed tokens with `sqlparse` and regex rules. The database role and read-only defaults provide an independent enforcement layer. A five-second statement timeout limits long-running statements. The tool usually adds a `LIMIT` when absent, fetches up to 200 rows by default, and formats up to 50 for the model. A returned row cap constrains data passed to the application. An expensive query can still do significant work before producing its first result. Curated data views and a dedicated checkpoint role would give a more precise privilege boundary than the demonstration setup. [SQL tool](../../src/agent/tools.py) · [Role setup](../../src/db.py)

## Practice

1. Write the `WHERE` clause for Microsoft FY2025 Q4 diluted EPS, including its likely unit. Where would you check the exact label?
2. An analyst obtains twice the reported annual revenue when using `SUM`. List two data-grain explanations.
3. Why would returning just `MAX(value)` be insufficient for the original Apple question?
4. What kind of SQL mistake can the retry node see, and what kind can it miss?

**Worked answers.** You would filter Microsoft, 2025, Q4, `Diluted EPS`, and `USD`, after checking distinct labels in the DB or schema prompt. The sum may combine a full-year row with its quarters, or duplicate observations of the same fact across source documents. `MAX` gives an amount but loses the quarter and provenance unless the query obtains those too. A misspelled column can trigger an execution error. A valid query that ranks segments instead of company totals can complete successfully.

[Next chapter: Language and vision models](04-language-and-vision-models.md)
