# 2. What a program actually does

Suppose we want the computer to say `124.3` when we give it `124300` in millions. It needs instructions that describe the conversion and a place to hold the input and result. That is programming at its smallest scale.

## Start with one instruction

```python
print(124300 / 1000)
```

Read from the inside out. `124300 / 1000` is a calculation. Python evaluates it and obtains `124.3`. `print(...)` displays the result in the terminal. `print` is a **function**, a named operation that accepts input. The parentheses contain what you give to it. The thing you give a function is called an **argument**.

You can try this without creating a file. Open PowerShell in the project folder and enter the command below. `python.exe` is the program that runs Python code. `-c` means run the code inside the following quotes. The `.` at the start of the path means start from the current folder. Once it prints `124.3`, the Python process exits.

```powershell
.\.venv\Scripts\python.exe -c "print(124300 / 1000)"
```

**PowerShell** is the shell where you type operating system commands. **Python** is the language and runtime that execute the code you supplied. The **operating system** arranges access to memory and the processor and starts programs when asked. A **process** is a running instance of a program. When this Python process exits, the value disappears from its working memory. What it printed can still be visible in the shell. A value written to a file will still be there when the process runs again.

## Names and types

```python
amount = 124300
billions = amount / 1000
print(billions)
```

Python first sees the integer value `124300` and associates it with the name `amount`. It reads that value when evaluating line two and associates the result with the name `billions`. You can use those same names later. This is an **assignment**. An equals sign tells Python to evaluate what is on the right and assign the result to the name on the left. `==` asks whether two values are equal. For example, `amount == 124300` evaluates to `True`. The distinction matters when Python filters records.

A **type** describes what kind of value something is and what operations make sense on it. `124300` is an integer. `124.3` is a float, a number represented with limited binary precision. `"Apple"` is a string, which means text. `True` and `False` are boolean values. `None` represents absence when the code deliberately uses it that way. Compare `3 + 4`, which is 7, with `"3" + "4"`, which is the string `"34"`. Digits in a file can be text until you parse them into numbers. This is why the ingestion code deliberately converts extracted strings before storing them.

## Collections keep related values together

```python
row = {"company": "Apple", "quarter": "Q1", "value": 124300}
print(row["quarter"])
```

The braces make a **dictionary**. Each entry pairs a key with a value, like the label and content of a box. In `"quarter": "Q1"`, the key is `quarter` and the value is `Q1`. `row["quarter"]` means take the dictionary named `row` and look up its `quarter` key. It prints `Q1`. A **list** holds items in order. Put two dictionaries inside square brackets and you have a list of records. `rows[0]` reads the first item because Python positions start at zero. `rows[0]["quarter"]` first gets that dictionary, then looks up the key inside it.

```python
rows = [
    {"quarter": "Q1", "metric_name": "Total Revenue", "value": 124300},
    {"quarter": "Q1", "metric_name": "iPhone Revenue", "value": 69138},
    {"quarter": "Q2", "metric_name": "Total Revenue", "value": 95359},
]

for row in rows:
    if row["metric_name"] == "Total Revenue":
        print(row["quarter"], row["value"])
```

Run it in your head before reading further. The first time through the loop, the first dictionary gets the name `row`. Its metric matches, so Python prints `Q1 124300`. Next `row` refers to the second dictionary. Its metric differs, so the print instruction is skipped. The third dictionary matches, which prints `Q2 95359`. The indentation tells Python which actions belong to the `for` loop and which action belongs to the `if`. The bare iPhone amount was real. The decision to exclude it came from comparing two labels.

## Why it works · Break a computation into smaller operations

An **algorithm** is a procedure for solving a problem. A solution for highest revenue could scan eligible rows one by one, remember the best seen so far, and replace it when a larger value appears. After seeing one row, the remembered row is the best of the first one. After seeing another, either the remembered row remains larger or the new row replaces it. This argument repeats for every row. At the end, the remembered row is the best of all eligible rows. A property that stays true as a loop runs is called an **invariant**. Here the invariant is “best contains the highest eligible row seen so far.” If no eligible row was seen, there is no winner.

You can pack a procedure into a function. A function has a boundary: the caller supplies input, the function performs steps, and `return` gives a result back to the caller. **Abstraction** means relying on that boundary without rethinking every inner step. A function called `to_billions(amount_in_millions)` can be used by many parts of the app because its name and arguments say what it expects. A function that silently assumes the wrong unit gives the wrong answer at every call site. The clearer the contract, the easier it is to build larger programs from small ones.

At runtime, Python creates objects in the process's memory. A **file** is stored information that can be reopened by this or another process. Saving a record to disk requires a way to express it as bytes or text. **JSON** is one way to write dictionaries and lists as text that another program can read. `json.loads(...)` reads JSON text and creates Python objects. `json.dumps(...)` produces JSON text from compatible Python objects. This conversion is called **serialization** when you turn an object into a storable or transferable format, and deserialization in the other direction. The JSON text and the live Python object have the same intended information in two different forms.

### How to read unfamiliar Python in this repo

Start at a function call and write down what crosses the boundary. `process_pdf(path)` gets a path and returns page objects. `retrieve(question)` gets text and returns ranked passages. Inside a function, identify where values are read, transformed or returned. Learn the syntax only as you meet it.

| Syntax you will meet | What to ask |
| --- | --- |
| `import json` | Which existing module provides the operation? |
| `def ...` and `return ...` | What goes in, what comes back, and under what conditions? |
| `class ...` | What kind of object is this, and what data or actions belong to it? |
| `try` and `except` | Which operation can fail, and what will the program do if it fails? |
| `with ...` | Which resource, such as a file or connection, is being opened and then cleaned up? |

`pip` installs reusable packages so you can import other people's tested code. A **virtual environment** is a separate installation area for the packages this project uses. The `.venv` project path in the PowerShell command selects that Python and its installed libraries. A Python **module** is a unit you can import, often one `.py` file. The app consists of modules, and the full handbook identifies which ones implement each stage. [Deeper Python and runnable JSON exercise](../01-python-and-data.md)

## Check your understanding

If you change `== "Total Revenue"` to `== "iPhone Revenue"`, what prints? What if the `print` is inside the loop but at the same indentation level as `if` and the `if` block has another valid instruction? Why do numbers sent over HTTP need a representation such as JSON?

**Check.** The first change prints only `Q1 69138`. In the second setup, `print` would run on each loop iteration after the conditional block. HTTP transfers bytes between processes. JSON specifies how those bytes represent strings, numbers, lists and records so the receiver can reconstruct the same structure.

[Next lesson · Representation and PDF extraction](03-representation.md)
