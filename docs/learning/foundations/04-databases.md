# 4. Databases and relational thinking

If there are four rows in a Python list, you can open the file, read all four, and look for the maximum. What changes when many people want to look up records, add new ones, search millions of values, or preserve consistency after a failure? A database is software built for those jobs.

## Picture a table before learning SQL

| Company | Fiscal year | Period | Metric | Value in USD millions |
| --- | ---: | --- | --- | ---: |
| Apple | 2025 | Q1 | Total Revenue | 124300 |
| Apple | 2025 | Q2 | Total Revenue | 95359 |
| Apple | 2025 | Q3 | Total Revenue | 94036 |
| Apple | 2025 | Q4 | Total Revenue | 102466 |
| Apple | 2025 | FY | Total Revenue | 416161 |

A table groups records with the same structure. A **row** is one record. A **column** is a named field, such as period or value. The table above has one number per company, period and metric. That description of what a row stands for is its **grain**. The real project adds units and provenance. It also has separate tables for product or business segments and chart observations because those facts have a different grain.

When you ask which quarter had the highest overall sales, first cross out the `FY` row. Then find the largest remaining value. If you sort first and take the top row without applying the period condition, you get `416161`, a perfectly real annual value that answers a different question. That is the whole idea of SQL filters before you learn any syntax.

## One SQL query in layers

Imagine the table is named `financial_metrics`. Read the query one row at a time. It describes what results you want, and the database chooses how to get them.

```sql
SELECT quarter, value
FROM financial_metrics
WHERE company = 'Apple'
  AND fiscal_year = 2025
  AND quarter IN ('Q1', 'Q2', 'Q3', 'Q4')
  AND metric_name = 'Total Revenue'
  AND unit = 'USD Millions'
ORDER BY value DESC
LIMIT 1
```

| Read in this order | Action |
| --- | --- |
| `FROM financial_metrics` | Start with company-level financial records. |
| `WHERE ...` | Keep only records that satisfy every `AND` condition. |
| `SELECT quarter, value` | Return these two fields from the eligible rows. |
| `ORDER BY value DESC` | Sort the returned rows by amount, largest first. |
| `LIMIT 1` | Give the caller the first row. |

The result is Q1 and 124,300. Add `source_doc` and `page_num` to the `SELECT` list if you want to show the supporting filing. Think of SQL as instructions for obtaining a **new result table** out of stored data. A `SELECT` query reads data. It can calculate derived values in its output while leaving the input rows alone.

## Why it works · Relational operations let you state a precise question

In a relational model, a relation can be thought of as a collection of structured tuples. A tuple here is one combination of values across named fields. Filtering which rows remain is called **selection**. Choosing which columns to return is called **projection**. Joining relations combines fields from rows that satisfy a matching condition. These operations matter because they formalize the way you reason on paper. You can combine filters and joins in SQL without describing each step of the underlying disk scan. SQL is **declarative**. The server has a **planner** that chooses an execution strategy using information like indexes, table sizes, and conditions.

### Joining · match facts that belong together

To compute iPhone's share of company revenue, you need a category value and a company-wide value for the same company and period. You can join the category table and the metric table using those shared fields, after selecting the iPhone and total revenue labels. If there is exactly one matching row on each side for the quarter, the join gives one pair and you calculate `69138 / 124300 × 100`, about 55.62%.

If you have two duplicate Q1 total rows and three duplicate Q1 segment rows, matching only on the period can produce six pairs. Each row on one side can match every row on the other side. This is why **join cardinality**, the number of rows that can match, matters. Think through how many matches you expect before summing results. SQL joins are excellent at following their specified conditions, even when those conditions are too broad for the business question.

### Aggregation · combine rows after choosing the right set

`SUM` adds, `COUNT` counts, and `MAX` returns a largest value. `GROUP BY` partitions rows into groups and applies the calculation per group. You might group expenses by company and fiscal year. Aggregation changes the result's grain. After `SUM` across four quarters, the resulting amount stands for the group, so several source pages may support it. Keeping only one page can make the calculation impossible to audit. `NULL` means missing or unknown. Replacing a missing quarter with zero can make a sum look precise while disguising missing evidence.

### Identity · distinguish a fact from its copies

A **primary key** uniquely identifies a row. The financial table has a numeric ID. Another **unique constraint** describes what counts as the same observation for ingestion. In this project that includes the company, period, metric, unit, and source file for company metrics. Multiple fields together form a **composite key**. Without a constraint or deduplication step, loading the same source twice can create extra copies and double a subsequent sum. The project uses an **upsert**, which inserts a row when its key is new and updates the existing row when the key already exists. A source filename is part of the key, allowing observations in different documents to coexist. An analyst still has to decide whether they represent the same underlying fact before aggregating.

### Indexes and transactions · reliability beneath the query

An **index** is extra information that helps the database locate rows. An index on company and period can help a query go to the area containing Apple FY2025 instead of reading everything. Building and maintaining indexes takes space and work on writes. The planner decides whether using one is preferable.

A **transaction** groups database operations. Imagine loading metric and segment records. If writing the second set fails, you may prefer to roll back the first set so nobody sees a half-loaded snapshot. Atomicity means changes in that transaction commit together or roll back together. Isolation deals with interactions between transactions running at the same time. Durability means that successfully committed data is meant to survive process failures under the store's guarantees. The transaction boundary here is the relational load. It does not make PostgreSQL, Qdrant and the BM25 file update as one unit. Multi-store consistency needs its own design.

## Where PostgreSQL fits

**PostgreSQL** is the relational database server. **SQL** is the language. **psycopg** is the Python driver that speaks to that server. **SQLAlchemy** helps the Python app manage database connections and statements. A connection is an open communication channel. **Pooling** reuses a limited set of channels so the application doesn't start from scratch for every query. In this project Python takes a model-generated SQL string, checks it, asks PostgreSQL to execute it through a restricted data connection, and passes the returned rows to another stage. Drafting a query and executing its math are different jobs, which is why you can debug each one separately. [Database code and SQL labs](../03-databases-and-sql.md)

## Check your understanding

If a query returns the right Q1 page and `69138`, what is the first thing to inspect? Is the reported number missing from the original report? Would retrying the exact same query give a new meaning?

**Check.** Inspect the table and metric filter. `69138` is genuinely on the page as iPhone revenue. A valid query with the same selection will keep answering the segment question. The fix is to change how the intent is represented and which table and filters implement it.

[Next lesson · What models learn](05-models.md)
