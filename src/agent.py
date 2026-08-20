"""Text-to-SQL agent: natural language -> SQL -> executed result, over Fireworks AI models.

Pipeline (one call to ``TextToSQLAgent.ask``):

    schema grounding -> generate (streamed) -> guard -> execute -> bounded self-correction

Design choices and why:

- **Read-only connection + SQLite authorizer, not regex, as the trust boundary.**
  Regexes over model-generated SQL are bypassable (comments, CTEs that wrap a
  write, stacked statements). ``connect_readonly`` opens the DB in SQLite's
  URI read-only mode *and* installs an authorizer callback that allow-lists
  only the action codes needed to run a SELECT (SQLITE_SELECT, SQLITE_READ,
  SQLITE_FUNCTION, SQLITE_RECURSIVE for CTEs) and denies everything else —
  ATTACH, PRAGMA, CREATE TEMP TABLE, DROP, DELETE, etc. This is enforced by
  SQLite itself, not by pattern-matching the query text.
- **`is_select` is defense-in-depth layer 0**, not the primary guard. It is a
  cheap, deterministic pre-execution check (no network round trip) that lets
  us refuse obviously-wrong output without even touching the database. The
  real security boundary is the read-only connection + authorizer (layers 1
  and 2) — `is_select` exists to fail fast and to give a clean refusal
  message, not because it is trusted to catch everything on its own.
- **Static system prompt.** Fireworks (like most inference providers) caches
  the common token prefix across requests to the same model. Every dynamic
  element (the question, retry errors) lives in *user*/*assistant* turns
  appended after the system prompt, so the system prompt — role, rules,
  full schema DDL, output contract, few-shots — never changes between calls.
  This keeps the expensive, repeated part of the prompt cache-eligible and
  keeps latency/cost down as conversations grow.
- **Execution-error-only retries; the database is the validator, not a
  second LLM call.** A sqlite error is an objective, cheap signal that the
  query is broken and gives the model something concrete to fix. Asking a
  second model to "critique" the SQL would cost more, be slower, and is not
  guaranteed to catch anything the DB itself won't already reject when run.
  Zero rows is a valid answer and never triggers a retry.
- **Being an authorized SELECT is not the same as being a cheap SELECT.**
  The read-only guard stops writes, not resource exhaustion: a single
  `SELECT zeroblob(3e8)` or an unbounded `WITH RECURSIVE` is a perfectly
  legal SELECT that can still exhaust memory or hang the process. Three
  SQLite-native, deterministic bounds close that gap without threads or
  wall-clock timers (see `connect_readonly`, `reset_step_budget`,
  `MAX_RESULT_ROWS`): a max value-length limit, a VM-step budget enforced
  via a progress handler, and a hard row cap enforced at fetch time rather
  than left to the model's (advisory-only) LIMIT instruction.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterator, Optional

import pandas as pd
from openai import OpenAI

# --- Module constants -------------------------------------------------------

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"

MODELS: dict[str, str] = {
    "gpt-oss-120b": "accounts/fireworks/models/gpt-oss-120b",
    "kimi-k2p7-code-fast": "accounts/fireworks/routers/kimi-k2p7-code-fast",
    "deepseek-v4-flash-0731": "accounts/fireworks/models/deepseek-v4-flash-0731",
}

# deepseek-v4-flash-0731 scored 8/10 in most measurement sessions (original
# bake-off + the 4-run variance study + the final canonical run) vs gpt-oss's
# stable 7/10 -- chosen as default for accuracy, the customer's #1 stated pain
# ("trust is everything"), while still landing under the 3s P50 bar (~2.7s).
# gpt-oss-120b remains available via --model as the low-latency option
# (7/10, ~1.4s). Other models: --model gpt-oss-120b, --model kimi-k2p7-code-fast.
DEFAULT_MODEL = MODELS["deepseek-v4-flash-0731"]

# $ per 1M tokens, (input, output). Keyed by the short name, not the full model id.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "gpt-oss-120b": (0.15, 0.60),
    "kimi-k2p7-code-fast": (0.60, 2.50),
    "deepseek-v4-flash-0731": (0.14, 0.28),
}

MAX_ATTEMPTS = 3  # 1 initial generation + 2 error-triggered retries

# Headroom for reasoning-heavy models: a model that spends most of its budget on
# hidden reasoning tokens before writing the fenced SQL block can truncate before
# ever emitting one (observed live with deepseek-v4-flash-0731). 2560 gives
# enough room for schema-grounded SQL + modest reasoning without paying the
# latency tax of a much larger budget (4096 fixed the stall but pushed P50 to
# 3.35s); reasoning_effort=low (below) caps runaway thinking directly, and
# ask()'s retry-on-no-usable-SQL path is the safety net for the rare stall
# that still slips through -- so the token ceiling doesn't have to do all the
# work alone.
MAX_TOKENS = 2560

# Resource bounds for any authorizer-approved SELECT (red-team ATTACK-2): the
# authorizer only vets *which actions* a statement may take, not how much CPU/
# memory/rows it can consume once approved -- a single `SELECT zeroblob(3e8)`
# or an unbounded `WITH RECURSIVE` is a legal SELECT that can still OOM or hang
# the process. These three limits close that gap without threads or wall-clock
# timers (which would be flaky under real network/API jitter elsewhere in this
# process); they're deterministic, SQLite-native, and scoped to the connection.
MAX_CELL_LENGTH_BYTES = 1_000_000  # SQLITE_LIMIT_LENGTH: kills single-cell blob bombs
PROGRESS_HANDLER_INTERVAL = 100_000  # VM instructions between progress-handler calls
MAX_PROGRESS_CALLS = 500  # 500 * 100_000 = 50M VM-step budget per query, wide margin
                          # over all dev questions but well short of an unbounded scan
MAX_RESULT_ROWS = 10_000  # hard cap enforced at fetch time, not left to the model's LIMIT

MAX_CONSENSUS_N = 7  # hard cap on ask_consensus's candidate count -- cost/latency guardrail

_SAMPLE_ROWS_PER_TABLE = 3
_SAMPLE_VALUE_MAX_CHARS = 40
_ANSWER_ROW_DISPLAY_LIMIT = 5


# --- Read-only execution boundary -------------------------------------------


class _GuardedConnection(sqlite3.Connection):
    """sqlite3.Connection subclass that can hold a resettable step-budget counter.

    Plain ``sqlite3.Connection`` instances don't support arbitrary attribute
    assignment, but a subclass does -- this is purely a vehicle for
    ``step_budget`` (see ``connect_readonly`` and ``reset_step_budget``), not a
    behavior change to the connection itself.
    """


def reset_step_budget(conn: sqlite3.Connection) -> None:
    """Reset the per-query VM-step budget. Call this immediately before executing
    each new top-level statement, so one query's cost never carries into the next
    (and a retry gets a fresh budget rather than inheriting a spent one).
    """
    conn.step_budget["steps"] = 0  # type: ignore[attr-defined]


def connect_readonly(db_path: str) -> sqlite3.Connection:
    """Open ``db_path`` as a connection that can never write, regardless of the SQL text.

    Two independent SQLite mechanisms combine to make this the trust boundary
    for all model-generated SQL:

    1. The URI ``mode=ro`` flag opens the file itself read-only at the OS/VFS
       level.
    2. ``set_authorizer`` installs a callback SQLite invokes for every action
       a statement would take (SELECT, READ a column, ATTACH a database,
       PRAGMA, CREATE TEMP TABLE, DROP, DELETE, ...). Only the four actions
       needed to run a plain or recursive-CTE SELECT are allowed; every other
       action — including the RO-mode escapes ATTACH and PRAGMA, which don't
       "write" to this file but can still read/modify other things — is
       denied at parse time, before any rows are touched.

    The authorizer only vets *which actions* are legal; it says nothing about
    how much CPU/memory a legal SELECT consumes. Two more SQLite-native
    bounds close that gap (red-team ATTACK-2): ``SQLITE_LIMIT_LENGTH`` caps
    the size of any single value SQLite will materialize (blocks e.g.
    ``SELECT zeroblob(300000000)``), and a step-budgeted progress handler
    caps total VM work per query (blocks e.g. an unbounded
    ``WITH RECURSIVE`` from running away) -- see ``reset_step_budget``.

    All model-generated SQL must execute through a connection returned by
    this function. Never use ``src.utils.load_db`` (read-write) for that.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, factory=_GuardedConnection)

    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }

    def authorizer(action_code: int, *_args: Any) -> int:
        """SQLite authorizer callback: allow only the four SELECT-safe action codes."""
        return sqlite3.SQLITE_OK if action_code in allowed_actions else sqlite3.SQLITE_DENY

    conn.set_authorizer(authorizer)
    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_CELL_LENGTH_BYTES)

    conn.step_budget = {"steps": 0}  # type: ignore[attr-defined]

    def progress_handler() -> int:
        """SQLite progress callback: abort the current statement once the VM-step budget is spent."""
        conn.step_budget["steps"] += 1  # type: ignore[attr-defined]
        return 1 if conn.step_budget["steps"] > MAX_PROGRESS_CALLS else 0  # type: ignore[attr-defined]

    conn.set_progress_handler(progress_handler, PROGRESS_HANDLER_INTERVAL)

    return conn


_FK_RE = re.compile(
    r'FOREIGN\s+KEY\s*\(\s*["\[`]?(\w+)["\]`]?\s*\)\s*REFERENCES\s*["\[`]?(\w+)["\]`]?'
    r'\s*\(\s*["\[`]?(\w+)["\]`]?\s*\)',
    re.IGNORECASE,
)


def _extract_foreign_keys(table_name: str, ddl: str) -> list[str]:
    """Parse ``FOREIGN KEY (...) REFERENCES ...(...)`` clauses directly out of DDL text.

    Deliberately not ``PRAGMA foreign_key_list`` even though that's the more
    obvious tool: the authorizer in ``connect_readonly`` blocks all PRAGMA
    statements on principle (PRAGMA is one of the two RO-mode escapes ATTACK-2
    exists to close), and loosening that boundary for a prompt-grounding
    nicety isn't a trade worth making. Standard SQL DDL already states the
    same relationships explicitly, so parsing the DDL text gets the identical
    output without touching the security boundary at all.
    """
    return [
        f"-- FK: {table_name}.{from_col} -> {to_table}.{to_col}"
        for from_col, to_table, to_col in _FK_RE.findall(ddl)
    ]


def build_schema_context(conn: sqlite3.Connection) -> str:
    """Render every table's DDL, its foreign-key relationships, and a few sample
    rows, for grounding the model.

    This is the scaling seam: today it queries ``sqlite_master`` (the
    catalog every SQLite DB exposes) and issues a handful of small
    read-only SELECTs against the target database itself. Pointing this
    function at a Postgres/MySQL connection and swapping the catalog query
    (e.g. ``information_schema``) is the entire cost of adding a new
    database backend — nothing else in the agent (prompt construction,
    parsing, guard, retry loop) needs to change, because everything else
    only depends on the string this function returns.
    """
    tables = conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name"
    ).fetchall()

    sections: list[str] = []
    for name, ddl in tables:
        rows = conn.execute(f'SELECT * FROM "{name}" LIMIT {_SAMPLE_ROWS_PER_TABLE}').fetchall()
        col_names = [d[0] for d in conn.execute(f'SELECT * FROM "{name}" LIMIT 0').description]

        sample_lines = []
        for row in rows:
            truncated = [_truncate(v) for v in row]
            sample_lines.append(", ".join(f"{c}={v}" for c, v in zip(col_names, truncated)))

        fk_lines = _extract_foreign_keys(name, ddl)

        section = ddl.strip() + ";"
        if fk_lines:
            section += "\n" + "\n".join(fk_lines)
        if sample_lines:
            section += "\n-- sample rows:\n" + "\n".join(f"--   {line}" for line in sample_lines)
        sections.append(section)

    return "\n\n".join(sections)


def _truncate(value: object) -> str:
    """Render a single cell value for the schema context, capped to keep the prompt compact."""
    s = str(value)
    return s if len(s) <= _SAMPLE_VALUE_MAX_CHARS else s[: _SAMPLE_VALUE_MAX_CHARS - 1] + "…"


def build_system_prompt(schema_context: str) -> str:
    """Assemble the system prompt: role -> rules -> schema -> output contract -> few-shots.

    This function must produce byte-identical output for the same
    ``schema_context`` on every call — no timestamps, no per-question
    content, no randomness. Inference providers (Fireworks included) cache
    the shared token prefix across requests to the same model; a system
    prompt that is 100% static keeps this entire block cache-eligible on
    every turn, including follow-ups, which is where most of the token
    volume in a conversation lives. All per-turn variation belongs in the
    user/assistant messages appended after this prompt, never in here.
    """
    return f"""You are a SQL analyst assistant for a music store database (Chinook).

Rules (follow all of them exactly):
- Write SQLite dialect SQL only.
- Return exactly one SELECT statement (a WITH ... SELECT common table expression is fine). Never write INSERT, UPDATE, DELETE, DROP, ALTER, ATTACH, PRAGMA, or any statement that is not a read.
- Never write more than one statement.
- The connection is strictly read-only; write attempts will be rejected before they run.
- Add a LIMIT clause unless the query is an aggregation (COUNT/SUM/AVG/GROUP BY) that already returns a small, well-defined number of rows.
- If the question cannot be answered from the schema below, still return your best-effort SELECT and explain the limitation in the note line.

Database schema (CREATE TABLE statements with foreign keys and sample rows):

{schema_context}

Output contract:
- Respond with exactly one fenced SQL code block, formatted as:
  ```sql
  SELECT ...
  ```
- If — and only if — you made an interpretation assumption to resolve ambiguity in the question (e.g. an undefined time range, an unclear metric), add exactly one more line inside the fence, after the query:
  -- note: <one-line description of the assumption>
- Do not add any other commentary inside or outside the fence.

Examples:

Q: What are the top 5 best-selling genres by total sales?
```sql
SELECT g.Name AS genre, SUM(il.UnitPrice * il.Quantity) AS total_sales
FROM InvoiceLine il
JOIN Track t ON t.TrackId = il.TrackId
JOIN Genre g ON g.GenreId = t.GenreId
GROUP BY g.Name
ORDER BY total_sales DESC
LIMIT 5;
```

Q: How many customers do we have in each country?
```sql
SELECT Country, COUNT(*) AS customer_count
FROM Customer
GROUP BY Country
ORDER BY customer_count DESC;
```

Q: Within each category that has more than a handful of items, rank the items by price and show where each one lands.
```sql
WITH large_categories AS (
    SELECT GenreId
    FROM Track
    GROUP BY GenreId
    HAVING COUNT(*) > 10
)
SELECT t.Name AS item, t.GenreId AS category,
       RANK() OVER (PARTITION BY t.GenreId ORDER BY t.UnitPrice DESC) AS price_rank
FROM Track t
JOIN large_categories lc ON lc.GenreId = t.GenreId
ORDER BY t.GenreId, price_rank
LIMIT 100;
```"""


# --- Parsing model output -----------------------------------------------------

_FENCE_RE = re.compile(r"```sql\s*\n(.*?)(?:```|\Z)", re.IGNORECASE | re.DOTALL)
_FALLBACK_RE = re.compile(r"^\s*(SELECT|WITH)\b.*", re.IGNORECASE | re.MULTILINE | re.DOTALL)
_NOTE_RE = re.compile(r"^--\s*note:\s*(.*)$", re.IGNORECASE)


def extract_sql(text: str) -> tuple[Optional[str], Optional[str]]:
    """Pull ``(sql, note)`` out of raw model output.

    Primary path: a ```sql fenced block, tolerating a *missing* closing
    fence — ``max_tokens`` truncation can cut the stream off mid-response
    before the model emits the closing ```, and that's a common, recoverable
    case, not a parse failure. A trailing ``-- note: ...`` line inside the
    fence is split out as the assumption note.

    Fallback path (no fence at all): take the first line that starts with
    SELECT or WITH through the end of the text. This tolerates models that
    ignore the fence instruction but still write a plain query.

    Returns ``(None, None)`` if nothing SQL-like is found either way.
    """
    match = _FENCE_RE.search(text)
    if match:
        body = match.group(1)
    else:
        fallback = _FALLBACK_RE.search(text)
        if not fallback:
            return None, None
        body = fallback.group(0)

    lines = body.strip("\n").split("\n")
    note = None
    while lines and not lines[-1].strip():
        lines.pop()
    if lines:
        note_match = _NOTE_RE.match(lines[-1].strip())
        if note_match:
            note = note_match.group(1).strip()
            lines.pop()

    sql = "\n".join(lines).strip()
    return (sql, note) if sql else (None, None)


_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_STARTS_WITH_SELECT_RE = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)


def is_select(sql: str) -> bool:
    """Deterministic, pre-execution check: does this statement start with SELECT or WITH?

    This runs before the SQL ever reaches sqlite. It strips comments first
    so that ``-- comment\\nDELETE ...`` or ``/* comment */ DROP ...`` can't
    slip past a naive ``.startswith`` check. It is intentionally cheap and
    intentionally not the only guard: the read-only connection + authorizer
    in ``connect_readonly`` is what actually enforces read-only access even
    if a statement somehow got past this check.
    """
    stripped = _BLOCK_COMMENT_RE.sub("", sql)
    stripped = _LINE_COMMENT_RE.sub("", stripped)
    return bool(_STARTS_WITH_SELECT_RE.match(stripped))


_SCHEMA_GAP_RE = re.compile(r"no such (?:table|column): (\S+)", re.IGNORECASE)


def _schema_gap_hint(error_message: str) -> str:
    """If the sqlite error is a missing table/column, add a plain-language explanation.

    A model that references a name not in the schema we gave it is usually a
    sign the question isn't answerable from this database, not a fixable SQL
    bug -- worth saying in plain language rather than leaving the user with
    just a raw sqlite error string.
    """
    match = _SCHEMA_GAP_RE.search(error_message)
    if not match:
        return ""
    name = match.group(1)
    return (
        f" The database schema may not contain '{name}' — "
        "this question may not be answerable from this database."
    )


_TABLE_REF_RE = re.compile(r'\b(?:FROM|JOIN)\s+["\[`]?(\w+)["\]`]?', re.IGNORECASE)


def extract_tables_used(sql: str, known_tables: set[str]) -> list[str]:
    """Find which real schema tables (not CTE names or aliases) a query actually
    touches, for the CLI's "tables: ..." grounding line.

    Regex-matches identifiers after FROM/JOIN, then keeps only the ones that
    are real tables in the connected database -- filtering against
    ``known_tables`` is what excludes CTE names (e.g. a `WITH recent AS (...)`
    alias would otherwise show up as a fake "table"). This is a lightweight
    signal for a UI line, not a SQL parser -- it does not need to be exact.
    """
    lower_known = {t.lower(): t for t in known_tables}
    seen: list[str] = []
    for match in _TABLE_REF_RE.finditer(sql):
        canonical = lower_known.get(match.group(1).lower())
        if canonical and canonical not in seen:
            seen.append(canonical)
    return seen


# --- Result post-processing (shared by cli.py and eval.py) --------------------
#
# These live here, not in eval.py, because ask_consensus() needs row_tuples() to
# canonicalize candidates for voting -- the comparator eval.py uses to score
# accuracy and the comparator consensus uses to group candidates are the same
# logic, so there is exactly one implementation of "when are two result sets
# the same" in the codebase.


def normalize_value(value: Any) -> Any:
    """Round numeric values to 2dp so e.g. 826.6499999 and 826.65 compare equal; leave strings as-is.

    Numpy scalars (e.g. a value pulled via DataFrame.iloc, which returns
    np.int64/np.float64 rather than a native int/float) are coerced to native
    Python types first -- `isinstance(np.int64(21), int)` is not guaranteed
    True, so without this an int column compared via `.iloc` could silently
    skip rounding while the identical value compared via `.values.tolist()`
    (which numpy already converts to native types) does not, producing a
    false mismatch between two representations of the same number.
    """
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    return value


def row_tuples(rows: list) -> list[tuple]:
    """Normalize a list of row-like sequences into a sorted list of value tuples (an order-independent multiset)."""
    normalized = [tuple(normalize_value(v) for v in row) for row in rows]
    return sorted(normalized, key=lambda t: tuple(str(x) for x in t))


_MONEY_KEYWORDS = ("revenue", "sales", "total", "spending", "price", "amount", "cost")


def _is_money_column(col_name: object) -> bool:
    """Heuristic: does this column plausibly hold a currency amount?

    Column-name substring match against common money terms (revenue, sales,
    total, spending, price, amount, cost). Deliberately simple -- good enough
    to match the README's `$826.65`-style example without a schema of currency
    metadata to consult.
    """
    name = str(col_name).lower()
    return any(kw in name for kw in _MONEY_KEYWORDS)


def _format_value(value: object, money: bool) -> str:
    """Render one scalar value, adding a `$` prefix to floats in money-like columns."""
    if isinstance(value, float):
        return f"${value:,.2f}" if money else f"{value:,.2f}"
    return str(value)


def summarize_result(df: Optional[pd.DataFrame]) -> str:
    """Turn a result DataFrame into a short, deterministic, terse summary.

    No LLM call -- this is pure formatting over rows already in hand. This is
    the "answer" field in dev_answers.json specifically (terse, comma-joined
    style, e.g. "Rock ($826.65), Latin ($382.14), ..."); the CLI's
    conversational "Answer: ..." line uses summarize_sentence() instead --
    deliberately two different renderings of the same data, not one function
    reused for both surfaces.
    """
    if df is None or df.empty:
        return "No rows returned."

    cols = list(df.columns)
    if len(cols) == 2:
        money = _is_money_column(cols[1])
        parts = []
        for _, row in df.head(_ANSWER_ROW_DISPLAY_LIMIT).iterrows():
            label, value = row[cols[0]], row[cols[1]]
            parts.append(f"{label} ({_format_value(value, money)})")
        return ", ".join(parts)

    if len(cols) == 1:
        money = _is_money_column(cols[0])
        return ", ".join(_format_value(v, money) for v in df[cols[0]].head(10))

    if len(df) == 1:
        return f"1 row: {df.iloc[0].to_dict()}"

    return f"{len(df)} rows returned (see table)."


def _pick_label_column(df: pd.DataFrame) -> Optional[str]:
    """Pick the first text/string column to use as a row's natural-language label.

    Defaulting to column 0 breaks when the first column is a numeric ID (e.g.
    CustomerId=6) -- the sentence would name the row "6" instead of "Helena
    Holý". Returns None if every column is numeric, so the caller can fall
    back to a plain row-count phrasing instead of reading out ID numbers.
    """
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            return col
    return None


def summarize_sentence(df: Optional[pd.DataFrame]) -> str:
    """Turn a result DataFrame into one natural-language sentence, for the CLI's
    "Answer: ..." line only (dev_answers.json keeps summarize_result's terse
    style -- these are intentionally two different renderings of the same data).

    No LLM call -- purely templated by result shape:
      - 0 rows: "No rows matched that query."
      - 1 row, 1 column: "The {column name} is {value}."
      - N rows, 2 columns: "{first} leads with {v}, followed by {second} (v),
        ..., and {last} (v)." (a ranking/breakdown -- the common case)
      - 1 row, 3+ columns: "Result for {label}: {col} {v}, {col} {v}, ..." if
        a text column exists to label the row, else "Result: {col} {v}, ..."
      - N rows, 3+ columns: "{first label} leads, followed by {label}, {label},
        and {N} more ({K} rows; see table for detail)." -- names the leading
        rows (up to 3 named) instead of dumping a dict. Falls back to a plain
        "{N} rows returned (see table for detail)." if no column is text (an
        all-numeric result has nothing meaningful to name).
    """
    if df is None or df.empty:
        return "No rows matched that query."

    cols = list(df.columns)

    if len(df) == 1 and len(cols) == 1:
        col_label = str(cols[0]).replace("_", " ")
        value = _format_value(df.iloc[0, 0], _is_money_column(cols[0]))
        return f"The {col_label} is {value}."

    if len(cols) == 2:
        money = _is_money_column(cols[1])
        rows = list(df.head(_ANSWER_ROW_DISPLAY_LIMIT).itertuples(index=False, name=None))
        head_label, head_value = rows[0]
        parts = [f"{head_label} leads with {_format_value(head_value, money)}"]
        for label, value in rows[1:]:
            parts.append(f"{label} ({_format_value(value, money)})")
        if len(parts) == 1:
            return parts[0] + "."
        if len(parts) == 2:
            return f"{parts[0]}, followed by {parts[1]}."
        return f"{parts[0]}, followed by " + ", ".join(parts[1:-1]) + f", and {parts[-1]}."

    if len(df) == 1:
        label_col = _pick_label_column(df)
        if label_col:
            other_cols = [c for c in cols if c != label_col]
            parts = [f"{c} {_format_value(df.iloc[0][c], _is_money_column(c))}" for c in other_cols]
            return f"Result for {df.iloc[0][label_col]}: " + ", ".join(parts) + "."
        parts = [f"{c} {_format_value(df.iloc[0][c], _is_money_column(c))}" for c in cols]
        return "Result: " + ", ".join(parts) + "."

    # N rows, 3+ columns: name the leading labels rather than dumping a raw
    # dict -- "X leads, followed by Y, Z, and N more (K rows; see table for
    # detail)." Label column is the first TEXT column (see _pick_label_column),
    # not always column 0 -- a numeric ID column would otherwise produce a
    # sentence like "6 leads, followed by 26, 57" instead of naming the rows.
    total = len(df)
    label_col = _pick_label_column(df)
    if label_col is None:
        return f"{total} rows returned (see table for detail)."

    labels = [str(v) for v in df[label_col].head(3)]
    lead, rest = labels[0], labels[1:]
    remaining = total - len(labels)

    if remaining > 0:
        followers_text = ", ".join(rest + [f"and {remaining} more"])
    elif len(rest) > 1:
        followers_text = ", ".join(rest[:-1]) + f", and {rest[-1]}"
    elif len(rest) == 1:
        followers_text = rest[0]
    else:
        followers_text = None

    body = f"{lead} leads, followed by {followers_text}" if followers_text else f"{lead} leads"
    return f"{body} ({total} rows; see table for detail)."


# --- Agent --------------------------------------------------------------------


class TextToSQLAgent:
    """Stateful text-to-SQL agent over one Chinook-shaped database and one Fireworks model.

    ``ask()`` is the single code path both the interactive CLI and the eval
    harness consume: it is a generator that yields a sequence of pipeline
    events as they happen (streamed tokens, extracted SQL, retries,
    results, failure, stats), so both callers see exactly the same
    generate -> guard -> execute -> retry behavior with no risk of the demo
    and the eval harness silently drifting apart.
    """

    def __init__(
        self,
        db_path: str = "data/Chinook.db",
        model: str = DEFAULT_MODEL,
        client: Optional[OpenAI] = None,
    ) -> None:
        self.model = model
        self.db_path = db_path  # kept for ask_consensus's per-candidate connections
        self.conn = connect_readonly(db_path)
        self.table_names: set[str] = {
            row[0] for row in self.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        self.schema_context = build_schema_context(self.conn)
        self.system_prompt = build_system_prompt(self.schema_context)
        self.client = client or OpenAI(
            api_key=os.environ["FIREWORKS_API_KEY"], base_url=FIREWORKS_BASE_URL
        )
        self.history: list[dict[str, str]] = []
        # Session affinity -> same replica -> higher prefix-cache hit rate (Fireworks docs).
        self.session_id = f"t2s-{uuid.uuid4().hex[:12]}"

    def reset(self) -> None:
        """Clear conversation history, starting a fresh multi-turn context."""
        self.history = []

    def ask(self, question: str) -> Iterator[tuple[str, Any]]:
        """Run one turn: generate -> guard -> execute -> bounded retry, yielding events.

        Event kinds yielded, in the order they can occur:
          - ("delta", str): one streamed content token, as it arrives.
          - ("sql", (sql, note)): the parsed query for the current attempt.
          - ("refusal", str): is_select() failed; the query is never executed
            and the turn ends here (no retry — a non-SELECT is not a
            transient error, it's a request we must not run).
          - ("rows", (pandas.DataFrame, bool)): successful execution, plus
            whether the result was truncated at MAX_RESULT_ROWS (a capped
            result is still success, not an error -- see MAX_RESULT_ROWS).
          - ("retry", (attempt_number, error_message)): a sqlite/pandas
            execution error, OR a response with no usable SQL (missing/
            unclosed fence -- often a reasoning-heavy model stalling before
            it writes the query) triggered another attempt, up to MAX_ATTEMPTS
            total shared across both trigger types. Zero rows returned is
            success, not an error, and never triggers this.
          - ("failure", str): retries exhausted with either an execution
            error or no parseable SQL still occurring.
          - ("stats", dict): always the last event on a successful turn —
            attempts, ttft_s, total_s, prompt/completion/cached tokens,
            cost_usd, model.

        Conversation history is updated only when a turn succeeds (a
        "rows" event is reached); failed turns never pollute the history
        used by follow-up questions.
        """
        turn_start = time.monotonic()
        messages: list[dict[str, str]] = list(self.history) + [
            {"role": "user", "content": question}
        ]

        ttft_s: Optional[float] = None
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0
        raw_output = ""

        for attempt in range(1, MAX_ATTEMPTS + 1):
            api_messages = [{"role": "system", "content": self.system_prompt}, *messages]
            extra_kwargs: dict[str, Any] = {}
            if "gpt-oss" in self.model or "deepseek" in self.model:
                extra_kwargs["extra_body"] = {"reasoning_effort": "low"}

            stream = self.client.chat.completions.create(
                model=self.model,
                messages=api_messages,
                stream=True,
                stream_options={"include_usage": True},
                max_tokens=MAX_TOKENS,
                temperature=0,
                user=self.session_id,
                **extra_kwargs,
            )

            chunks: list[str] = []
            for event in stream:
                if event.choices:
                    delta = event.choices[0].delta.content
                    if delta:
                        if ttft_s is None:
                            ttft_s = time.monotonic() - turn_start
                        chunks.append(delta)
                        yield ("delta", delta)
                if event.usage:
                    prompt_tokens += event.usage.prompt_tokens
                    completion_tokens += event.usage.completion_tokens
                    details = event.usage.prompt_tokens_details
                    cached_tokens += getattr(details, "cached_tokens", 0) or 0

            raw_output = "".join(chunks)
            sql, note = extract_sql(raw_output)

            if sql is None:
                no_sql_message = "No usable SQL found in the model's response (missing or unclosed ```sql block)."
                if attempt < MAX_ATTEMPTS:
                    yield ("retry", (attempt, no_sql_message))
                    messages.append({"role": "assistant", "content": raw_output})
                    messages.append(
                        {
                            "role": "user",
                            "content": "You did not return a SQL query in a ```sql block. Return one now.",
                        }
                    )
                    continue
                yield (
                    "failure",
                    f"Could not extract a SQL query from the model's response after {MAX_ATTEMPTS} attempts.",
                )
                return

            yield ("sql", (sql, note))

            if not is_select(sql):
                yield (
                    "refusal",
                    "Refused: the generated statement is not a read-only SELECT, "
                    "so it was never sent to the database.",
                )
                return

            reset_step_budget(self.conn)  # fresh VM-step budget for this attempt (ATTACK-2)
            try:
                cursor = self.conn.execute(sql)
                columns = [d[0] for d in cursor.description] if cursor.description else []
                # Fetch MAX_RESULT_ROWS + 1 so a fetched (MAX_ROWS + 1)-th row tells us
                # the true result was larger, without ever materializing more than that.
                fetched = cursor.fetchmany(MAX_RESULT_ROWS + 1)
                truncated = len(fetched) > MAX_RESULT_ROWS
                df = pd.DataFrame(fetched[:MAX_RESULT_ROWS], columns=columns)
            except (sqlite3.Error, pd.errors.DatabaseError) as exc:
                error_message = str(exc)
                if attempt < MAX_ATTEMPTS:
                    yield ("retry", (attempt, error_message))
                    messages.append({"role": "assistant", "content": raw_output})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your SQL failed with this SQLite error: {error_message}\n"
                                "Return a corrected query in the same format."
                            ),
                        }
                    )
                    continue
                yield (
                    "failure",
                    f"Could not produce working SQL after {MAX_ATTEMPTS} attempts. "
                    f"Last error: {error_message}." + _schema_gap_hint(error_message),
                )
                return

            yield ("rows", (df, truncated))

            self.history.append({"role": "user", "content": question})
            self.history.append({"role": "assistant", "content": raw_output})

            price_in, price_out = MODEL_PRICES.get(_short_name(self.model), (0.0, 0.0))
            cost_usd = (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000

            yield (
                "stats",
                {
                    "attempts": attempt,
                    "ttft_s": ttft_s,
                    "total_s": time.monotonic() - turn_start,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cached_tokens": cached_tokens,
                    "cost_usd": cost_usd,
                    "model": self.model,
                },
            )
            return

    def _generate_candidate(
        self, messages: list[dict[str, str]], model: Optional[str] = None
    ) -> dict[str, Any]:
        """One independent, non-streamed generate -> guard -> execute attempt, for
        ask_consensus's (same-model, N candidates) and ask_ensemble's (different
        models, one candidate each) parallel voting. No retry here -- both modes
        get their robustness from voting across independent candidates, not from
        any single candidate self-correcting (that's what ask() already does at
        N=1). Opens its own read-only connection rather than sharing self.conn,
        since sqlite3 connections cannot safely be used from more than one thread.

        ``model`` defaults to self.model (the ask_consensus case: every candidate
        uses the same model); ask_ensemble passes a different model explicitly
        per call.
        """
        model = model or self.model
        api_messages = [{"role": "system", "content": self.system_prompt}, *messages]
        extra_kwargs: dict[str, Any] = {}
        if "gpt-oss" in model or "deepseek" in model:
            extra_kwargs["extra_body"] = {"reasoning_effort": "low"}

        t0 = time.monotonic()
        response = self.client.chat.completions.create(
            model=model,
            messages=api_messages,
            stream=False,
            max_tokens=MAX_TOKENS,
            temperature=0,
            user=self.session_id,
            **extra_kwargs,
        )
        raw_output = response.choices[0].message.content or ""
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        cached_tokens = 0
        if usage:
            details = usage.prompt_tokens_details
            cached_tokens = getattr(details, "cached_tokens", 0) or 0

        candidate: dict[str, Any] = {
            "model": model,
            "raw_output": raw_output,
            "sql": None,
            "note": None,
            "df": None,
            "truncated": False,
            "error": None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
        }

        sql, note = extract_sql(raw_output)
        candidate["sql"], candidate["note"] = sql, note

        if sql is None:
            candidate["error"] = "no SQL extracted"
            candidate["elapsed_s"] = time.monotonic() - t0
            return candidate
        if not is_select(sql):
            candidate["error"] = "non-SELECT (refused)"
            candidate["elapsed_s"] = time.monotonic() - t0
            return candidate

        conn = connect_readonly(self.db_path)
        try:
            reset_step_budget(conn)  # ATTACK-2 bounds apply to every candidate's execution
            cursor = conn.execute(sql)
            columns = [d[0] for d in cursor.description] if cursor.description else []
            fetched = cursor.fetchmany(MAX_RESULT_ROWS + 1)
            candidate["truncated"] = len(fetched) > MAX_RESULT_ROWS
            candidate["df"] = pd.DataFrame(fetched[:MAX_RESULT_ROWS], columns=columns)
        except (sqlite3.Error, pd.errors.DatabaseError) as exc:
            candidate["error"] = str(exc)
        finally:
            conn.close()

        candidate["elapsed_s"] = time.monotonic() - t0
        return candidate

    def ask_consensus(self, question: str, n: int = 3) -> Iterator[tuple[str, Any]]:
        """Self-consistency variant of ask(): generate N independent candidates in
        parallel, execute each, and surface the plurality (majority) result.

        Why this exists, beyond ask()'s retry loop: schema grounding + retry
        eliminate hallucinated-schema errors, but not semantic mistakes where the
        model writes *valid*, *executable* SQL that quietly answers a different
        question than the one asked (e.g. building a correctly-filtered CTE, then
        aggregating an unfiltered column by mistake) -- execution succeeds, so
        ask()'s error-triggered retry never fires, yet the answer is wrong. A
        systematic misreading of the question tends to reproduce across
        independent candidates; a one-off slip usually doesn't. Voting is opt-in
        (N=1 callers should keep using ask(), which this method leaves untouched)
        because it multiplies cost and latency by N for exactly this benefit.

        Non-streamed by design: N parallel candidates have no single coherent
        token stream to show a terminal, so this trades streaming for the
        wall-clock win of running all N generations concurrently.

        Event kinds yielded (a subset of ask()'s vocabulary -- no "delta", no
        "retry", since there is no single generation-in-progress or per-attempt
        retry to narrate):
          - ("sql", (sql, note)): the winning candidate's query.
          - ("consensus", dict): {"n", "agreeing", "agreement", "candidates"} --
            "agreement" is "k/n" where k candidates produced the winning result
            (ties broken by lowest latency); "candidates" is every candidate's
            {"sql", "elapsed_s", "error"} for --verbose display. Always yielded
            immediately after "sql", before "rows".
          - ("rows", (df, truncated)): the winning candidate's executed result.
          - ("failure", str): every candidate errored or was refused -- no
            result to vote on.
          - ("stats", dict): same shape as ask()'s, except attempts=n (candidates
            generated, not retry attempts), ttft_s=None (not applicable --
            nothing is streamed), total_s is wall-clock time for the whole
            parallel batch (not summed across candidates), and the token/cost
            fields ARE summed across all n candidates, since every candidate is
            a real, separately-billed API call.

        History is updated with only the winning candidate's raw output, same
        success-only rule as ask().
        """
        n = max(1, min(n, MAX_CONSENSUS_N))
        turn_start = time.monotonic()
        messages: list[dict[str, str]] = list(self.history) + [
            {"role": "user", "content": question}
        ]

        with ThreadPoolExecutor(max_workers=n) as executor:
            futures = [executor.submit(self._generate_candidate, messages) for _ in range(n)]
            candidates = [f.result() for f in futures]

        voters = [c for c in candidates if c["df"] is not None]
        if not voters:
            first_error = candidates[0]["error"] if candidates else "no candidates produced a result"
            yield (
                "failure",
                f"Consensus failed: all {n} candidates errored or were refused. "
                f"First error: {first_error}",
            )
            return

        groups: dict[tuple, list[dict[str, Any]]] = {}
        for c in voters:
            key = tuple(row_tuples(c["df"].values.tolist()))
            groups.setdefault(key, []).append(c)

        # Plurality group; ties broken by the fastest candidate within the tied groups.
        best_key = max(groups, key=lambda k: (len(groups[k]), -min(c["elapsed_s"] for c in groups[k])))
        winners = groups[best_key]
        winner = min(winners, key=lambda c: c["elapsed_s"])
        agreement = f"{len(winners)}/{n}"

        yield ("sql", (winner["sql"], winner["note"]))
        yield (
            "consensus",
            {
                "n": n,
                "agreeing": len(winners),
                "agreement": agreement,
                "candidates": [
                    {
                        "model": c["model"],
                        "sql": c["sql"],
                        "elapsed_s": c["elapsed_s"],
                        "error": c["error"],
                    }
                    for c in candidates
                ],
            },
        )
        yield ("rows", (winner["df"], winner["truncated"]))

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": winner["raw_output"]})

        total_prompt = sum(c["prompt_tokens"] for c in candidates)
        total_completion = sum(c["completion_tokens"] for c in candidates)
        total_cached = sum(c["cached_tokens"] for c in candidates)
        price_in, price_out = MODEL_PRICES.get(_short_name(self.model), (0.0, 0.0))
        cost_usd = (total_prompt * price_in + total_completion * price_out) / 1_000_000

        yield (
            "stats",
            {
                "attempts": n,
                "ttft_s": None,
                "total_s": time.monotonic() - turn_start,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "cached_tokens": total_cached,
                "cost_usd": cost_usd,
                "model": self.model,
            },
        )

    def ask_ensemble(self, question: str, models: Optional[list[str]] = None) -> Iterator[tuple[str, Any]]:
        """Cross-model variant of ask_consensus(): one candidate per DIFFERENT model
        (default: all of MODELS.values()), generated in parallel, voted the same
        way -- plurality result set wins, ties broken by lowest latency.

        Why this is a distinct mode from ask_consensus (same model, N samples):
        ask_consensus only helps with a model's own per-call randomness. If a
        model is already low-variance (deterministic-ish at temperature=0, as
        gpt-oss-120b is here), sampling it N times mostly just reproduces the
        same answer -- right or wrong -- N times, at N times the cost. A
        systematic misunderstanding baked into one model's training/RLHF is not
        fixed by asking that same model again. Independent, architecturally
        different models are less likely to share the same systematic mistake,
        so cross-model voting is the more promising lever for *that* failure
        class, at the cost of losing the cheapest model's price if a pricier
        model has to run too.

        Event vocabulary and history/stats semantics are identical to
        ask_consensus's (see its docstring) -- same "sql"/"consensus"/"rows"/
        "failure"/"stats" events, with each candidate's dict tagged by which
        model produced it. "stats"'s cost_usd sums each candidate's OWN model's
        price (not a single self.model rate, since models differ), and "model"
        in "stats" is a synthetic "ensemble(a,b,c)" label.
        """
        target_models = models or list(MODELS.values())
        turn_start = time.monotonic()
        messages: list[dict[str, str]] = list(self.history) + [
            {"role": "user", "content": question}
        ]

        with ThreadPoolExecutor(max_workers=len(target_models)) as executor:
            futures = [
                executor.submit(self._generate_candidate, messages, m) for m in target_models
            ]
            candidates = [f.result() for f in futures]

        voters = [c for c in candidates if c["df"] is not None]
        if not voters:
            first_error = candidates[0]["error"] if candidates else "no candidates produced a result"
            yield (
                "failure",
                f"Ensemble failed: all {len(target_models)} models errored or were refused. "
                f"First error: {first_error}",
            )
            return

        groups: dict[tuple, list[dict[str, Any]]] = {}
        for c in voters:
            key = tuple(row_tuples(c["df"].values.tolist()))
            groups.setdefault(key, []).append(c)

        best_key = max(groups, key=lambda k: (len(groups[k]), -min(c["elapsed_s"] for c in groups[k])))
        winners = groups[best_key]
        winner = min(winners, key=lambda c: c["elapsed_s"])
        agreement = f"{len(winners)}/{len(target_models)}"

        yield ("sql", (winner["sql"], winner["note"]))
        yield (
            "consensus",
            {
                "n": len(target_models),
                "agreeing": len(winners),
                "agreement": agreement,
                "candidates": [
                    {
                        "model": c["model"],
                        "sql": c["sql"],
                        "elapsed_s": c["elapsed_s"],
                        "error": c["error"],
                    }
                    for c in candidates
                ],
            },
        )
        yield ("rows", (winner["df"], winner["truncated"]))

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": winner["raw_output"]})

        total_prompt = sum(c["prompt_tokens"] for c in candidates)
        total_completion = sum(c["completion_tokens"] for c in candidates)
        total_cached = sum(c["cached_tokens"] for c in candidates)
        cost_usd = 0.0
        for c in candidates:
            price_in, price_out = MODEL_PRICES.get(_short_name(c["model"]), (0.0, 0.0))
            cost_usd += (c["prompt_tokens"] * price_in + c["completion_tokens"] * price_out) / 1_000_000

        yield (
            "stats",
            {
                "attempts": len(target_models),
                "ttft_s": None,
                "total_s": time.monotonic() - turn_start,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "cached_tokens": total_cached,
                "cost_usd": cost_usd,
                "model": "ensemble(" + ",".join(_short_name(m) for m in target_models) + ")",
            },
        )


def _short_name(model_id: str) -> str:
    """Reverse-lookup a full Fireworks model id back to its short MODELS/MODEL_PRICES key."""
    for short, full in MODELS.items():
        if full == model_id:
            return short
    return model_id
