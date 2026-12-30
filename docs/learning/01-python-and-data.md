# 1. Programs, files, Python, and data

Imagine you have the amount `124300` in a file and want your computer to print `$124.3 billion`. Begin by distinguishing the **instructions** from the **data**. The instructions say to read the value and divide by a thousand. The data is the value itself. When you change the question or the amount without changing the instructions, the same program can work on the new input.

## Files, folders, terminal, and processes

A **file** is a named sequence of bytes. A folder groups files. Extensions tell people and programs how the contents are meant to be read. `.py` is Python source code, `.json` is a text data format, `.pdf` is a document format, and `.sql` is a file containing database statements. The folder your terminal is currently in is its **working directory**. A relative path such as `data/eval_dataset.json` starts there. An absolute path starts at a drive and specifies the full location.

**PowerShell** is the shell in this workspace. You type commands into it. A command can start another program, such as Python. That running instance is a **process** with its own memory and access to files and services. When you close a process, its ordinary memory disappears. Files and database rows can survive it. This explains the difference between saving conversation state in PostgreSQL and keeping it in the API process's memory.

```powershell
Get-Location
Get-ChildItem
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "print(124300 / 1000)"
```

The last command starts Python, runs the code after `-c`, prints `124.3`, and exits. PowerShell starts the process. Python evaluates the expression. The working directory tells Python where relative file paths begin.

## Read a few lines of Python

```python
revenue_millions = 124300
revenue_billions = revenue_millions / 1000
print(f"Revenue was ${revenue_billions:.1f} billion")
```

`revenue_millions` is a **variable**, a name for a value. The `=` here assigns a value. The expression to its right is evaluated first. `124300` is an integer, `/` performs division and yields a float, and `print` displays its argument. `f"..."` is an f-string. It fills braces using a Python expression, and `:.1f` controls the display precision. The number and its display text now have separate roles. Keep numeric data numeric until you need to show it to someone.

| Type | Example | What it means here |
| --- | --- | --- |
| `int` | `2025` | A whole number such as a fiscal year or page. |
| `float` | `124.3` | A number represented by binary floating-point. Useful for calculations, with finite rounding precision. |
| `str` | `"Total Revenue"` | Text such as a label, prompt, or filename. |
| `bool` | `True` | A true/false value, such as whether input passed a rule. |
| `None` | `None` | A missing value, such as a citation with no known page. |
| `list` | `["Q1", "Q2"]` | An ordered collection. Python indexes start at zero. |
| `dict` | `{"quarter": "Q1"}` | A collection of values looked up by keys. |
| `tuple` | `("Apple", 2025, "Q1")` | An ordered fixed collection useful as a composite key. |
| `set` | `{"Q1", "Q2"}` | A collection of distinct values, useful for membership or deduplication. |

Now look at two records. They both have a `value`, but `metric_name` tells you what the value means.

```python
rows = [
    {"quarter": "Q1", "metric_name": "Total Revenue", "value": 124300},
    {"quarter": "Q1", "metric_name": "iPhone Revenue", "value": 69138},
    {"quarter": "Q2", "metric_name": "Total Revenue", "value": 95359},
]


def highest_quarter(rows, metric_name):
    matches = []
    for row in rows:
        if row["metric_name"] == metric_name:
            matches.append(row)
    if not matches:
        return None
    return max(matches, key=lambda row: row["value"])


result = highest_quarter(rows, "Total Revenue")
print(result["quarter"], result["value"])
```

Read the function in execution order. `def` creates a reusable block that accepts `rows` and `metric_name` as arguments. The list starts empty. `for` visits each row. `if` tests whether the labels are equal using `==`. `append` adds matching rows. `max` asks its `key` function how to rank each row. `lambda row: row["value"]` is a short function that gives it the numeric value. `return` hands the result back. Indentation tells Python which instructions belong to each block. The project performs this kind of selection in SQL so the database can do the work over durable records.

### Reading project Python without getting stuck

- `list[dict[str, object]]` describes a list of dictionaries. `str | None` means text or a missing value. A **type hint** communicates a contract to readers and tooling. Pydantic supplies runtime validation where the project uses its models.
- `row["quarter"]` expects the field and raises `KeyError` when absent. `row.get("quarter")` can return `None`. Choose based on whether the field is required.
- A **class** defines behavior or data shared by objects of that type. `HybridRetriever(settings)` creates an object that knows its retrieval settings. `retriever.retrieve(...)` calls a method on it. `self` is that object inside the method.
- A **dataclass** generates ordinary data-container methods from field definitions. `TextChunk` uses one. A **Pydantic model** also provides parsing and validation. The project uses those at data and model boundaries.
- A **decorator**, such as `@lru_cache` or `@app.post(...)`, applies behavior to the function below it. In these examples the behavior is caching a result or registering a web route.
- `try` runs a block that may fail. `except` handles a matching exception, and `finally` runs cleanup. `with` manages a resource such as a database connection and releases it when control leaves the block. A context manager can also define a transaction boundary.
- A **generator** produces values over time with `yield`. An **async** function can wait at `await` while the server works on other tasks. The SSE endpoint uses both concepts when sending events. Chapter 7 shows what actually travels over the connection.

## Read a real JSON file

JSON represents structured data as text. Its objects and arrays correspond to Python dictionaries and lists. JSON `true`, `false`, and `null` become `True`, `False`, and `None` in Python. JSON uses double quotes for strings. A file may contain valid JSON and still be missing required business fields. A **schema** names expected fields and types, and may impose rules such as `confidence` falling between zero and one.

Run this in PowerShell from the project root. The `@'` and `'@` lines surround a literal multiline string. The pipe sends that text to Python. The `-` tells Python to read code from standard input.

```powershell
@'
import json
from pathlib import Path

path = Path("data/processed/extractions/AAPL_FY25_Q1_Earnings_Release_p003.json")
page = json.loads(path.read_text(encoding="utf-8"))
for row in page["financial_metrics"]:
    if row["metric_name"] == "Total Revenue":
        print(row["fiscal_year"], row["quarter"], row["value"], row["unit"], row["page_num"])
'@ | .\.venv\Scripts\python.exe -
```

You should see figures for both FY2025 Q1 and the FY2024 Q1 comparison on page 3. The fiscal year field is necessary precisely because one page can contain multiple reporting periods. Run it again with `if row["metric_name"] == "Total Revenue" and row["fiscal_year"] == 2025:`. Predict why one result disappears before you run it. [Cached page](../../data/processed/extractions/AAPL_FY25_Q1_Earnings_Release_p003.json)

## Modules, packages, dependencies, and configuration

A **module** is the importable unit of code. `from pathlib import Path` loads a class from Python's standard library. `from pydantic import BaseModel` uses an installed third-party library. `from src.config import get_settings` imports your project code. A **package** groups modules. `python -m src.ingestion.run_pipeline` asks Python to locate that module via its import paths and run its entry point. A call such as `if __name__ == "__main__": main()` allows its functions to be imported separately.

`pip` installs packages. `requirements.txt` lists what should be installed and version constraints. A Python **virtual environment** gives the project a separate package installation. It explains why a global `python` command may lack a package present in `.venv\Scripts\python.exe`. The `requirements.txt` ranges allow updates. The exact installed environment can be inspected using `python -m pip list`. A transitive dependency is a library installed because another package requires it, such as the machine-learning framework used by the embedding library. [Declared dependencies](../../requirements.txt)

Configuration answers questions such as which database host to connect to or which model to use. In this project a Pydantic `Settings` class reads defaults, environment variables, and an optional `.env` file. The example file documents configuration names. Keep credentials in configuration provided by the environment. Source code can then ask for `settings.postgres_host` while the same program runs with different hosts. `get_settings()` caches the settings instance within the process. [Settings code](../../src/config.py) · [Example settings](../../.env.example)

## Check your understanding

1. Why keep `124300` numeric and `USD Millions` in a separate field?
2. What is lost when a process stops? What persists?
3. Why can schema validation accept a wrong answer?
4. What is the difference between `row["value"]`, `row.get("value")`, and `row["value"] == 124300`?

**Worked answers.** A number can be sorted, summed and compared consistently, while its unit tells you which comparisons make sense. Ordinary process memory is lost, while files and successfully committed database data persist. A number can fit the schema and still belong to the wrong period or metric. The first expression retrieves a required value, the second can yield a missing value without raising `KeyError`, and the third performs a boolean comparison.

[Next chapter: Earnings reports and ingestion](02-reports-and-ingestion.md)
