"""Interactive text-to-SQL CLI. Run with: `uv run cli` or `python -m src.cli`.

This module is rendering only — all model/DB logic lives in `src.agent`.
Every turn is driven by consuming `TextToSQLAgent.ask()`'s event stream and
mapping each event to a terminal-friendly line or panel. Nothing here parses
model output, executes SQL, or makes retry decisions; that keeps the CLI and
the eval harness (`src.eval`) provably in sync, since both consume the exact
same generator.

UX principle (from the PRD's CLI UX Contract): show the process, never the
internals. Raw tracebacks, prompts, and token noise are never printed; every
pipeline stage (generating, parsed SQL, retrying, executed, failed) is
visible as a short, distinct line instead.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from src.agent import (
    DEFAULT_MODEL,
    MAX_CONSENSUS_N,
    MAX_RESULT_ROWS,
    MODELS,
    TextToSQLAgent,
    extract_tables_used,
    summarize_sentence,
)
from src.utils import load_db, print_table_schema

ROW_DISPLAY_LIMIT = 20
LOG_PATH = Path("logs/queries.jsonl")

EXAMPLE_QUESTIONS = [
    "What are the top 5 best-selling genres by total sales?",
    "List all albums by the artist 'AC/DC'.",
    "How many tracks are there in each playlist?",
]

COMMANDS_TEXT = (
    "  [bold]help[/bold]             show this message\n"
    "  [bold]schema <table>[/bold]   show the DB schema, optionally for one table\n"
    "  [bold]clear[/bold]            reset the conversation (start a fresh context)\n"
    "  [bold]exit[/bold] / [bold]quit[/bold]      leave the CLI"
)


def parse_args() -> argparse.Namespace:
    """Parse CLI flags: which model/db to use, verbosity, and an optional one-shot question."""
    short_names = ", ".join(MODELS.keys())
    parser = argparse.ArgumentParser(description="Interactive text-to-SQL CLI over Chinook.")
    parser.add_argument(
        "--model",
        default="gpt-oss-120b",
        help=f"short model name ({short_names}). Default: gpt-oss-120b.",
    )
    parser.add_argument("--db", default="data/Chinook.db", help="path to the SQLite database.")
    parser.add_argument(
        "--verbose", action="store_true", help="show per-query timings, tokens, and cost."
    )
    parser.add_argument(
        "--question", default=None, help="ask one question non-interactively, then exit."
    )
    parser.add_argument(
        "--consensus",
        type=int,
        default=1,
        metavar="N",
        help=f"generate N candidates in parallel and vote on the result (default: 1, today's "
        f"single-call behavior). Costs ~Nx tokens/latency for improved reliability on semantically "
        f"tricky questions. Capped at {MAX_CONSENSUS_N}.",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help=f"generate one candidate per model ({short_names}) in parallel and vote on the "
        "result, instead of --consensus's N-samples-of-one-model. Mutually exclusive with "
        "--consensus (ensemble wins if both are passed).",
    )
    parser.add_argument(
        "--no-log",
        dest="log",
        action="store_false",
        default=True,
        help=f"don't append each turn to {LOG_PATH} (logging is on by default).",
    )
    return parser.parse_args()


def log_query(record: dict[str, Any]) -> None:
    """Append one JSON line per turn to logs/queries.jsonl -- the debugging surface
    and the mechanism for growing the eval set from real usage later. Never logs
    secrets: only the question, generated SQL, and result metadata are recorded,
    never the API key, the full system prompt, or raw HTTP request/response data.
    """
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def resolve_model(short_or_full: str) -> str:
    """Map a short model name (e.g. 'gpt-oss-120b') to its full Fireworks model id."""
    return MODELS.get(short_or_full, short_or_full)


def print_banner(console: Console, agent: TextToSQLAgent, db_path: str) -> None:
    """Launch banner: DB name, table count, example questions, and available commands."""
    table_count = agent.conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'"
    ).fetchone()[0]

    examples = "\n".join(f'  • "{q}"' for q in EXAMPLE_QUESTIONS)
    body = (
        f"[bold cyan]Text-to-SQL CLI[/bold cyan]  ·  {db_path}  ·  {table_count} tables\n\n"
        f"[bold]Try asking:[/bold]\n{examples}\n\n"
        f"[bold]Commands:[/bold]\n{COMMANDS_TEXT}"
    )
    console.print(Panel(body, border_style="cyan"))


def print_help(console: Console) -> None:
    """Reprint the available REPL commands (also shown in the launch banner)."""
    console.print(Panel(COMMANDS_TEXT, title="Commands", border_style="cyan"))


def format_cell(value: object) -> str:
    """Render one result-table cell, rounding floats for readable display."""
    if isinstance(value, float):
        return f"{value:,.2f}"
    if value is None:
        return "[dim]NULL[/dim]"
    return str(value)


def render_results_table(console: Console, df: pd.DataFrame) -> None:
    """Render a result DataFrame as a rich table, capped at ROW_DISPLAY_LIMIT rows."""
    if df.empty:
        console.print("[dim](no rows)[/dim]")
        return

    table = Table(show_header=True, header_style="bold")
    for col in df.columns:
        numeric = pd.api.types.is_numeric_dtype(df[col])
        table.add_column(str(col), justify="right" if numeric else "left")

    for _, row in df.head(ROW_DISPLAY_LIMIT).iterrows():
        table.add_row(*[format_cell(v) for v in row])

    console.print(table)
    if len(df) > ROW_DISPLAY_LIMIT:
        console.print(f"[dim]showing {ROW_DISPLAY_LIMIT} of {len(df)} rows[/dim]")


def stage_tag(n: int, verbose: bool) -> str:
    """Return a "[n/4] " numbered-stage prefix, only when --verbose (off by default --
    the default flow already narrates each stage as a distinct line; this just adds
    explicit step numbers for users who want to follow the pipeline more closely)."""
    return f"[{n}/4] " if verbose else ""


def render_stats(console: Console, stats: dict, verbose: bool) -> None:
    """Print the turn's total time, and (with --verbose) tokens/cost/attempts detail."""
    console.print(f"[dim]{stage_tag(4, verbose)}✓ {stats['total_s']:.2f}s total[/dim]")
    if verbose:
        ttft = f"{stats['ttft_s']:.2f}s" if stats["ttft_s"] is not None else "n/a"
        console.print(
            f"[dim]  {stats['prompt_tokens']} in / {stats['completion_tokens']} out tokens "
            f"(cached: {stats['cached_tokens']}) · ${stats['cost_usd']:.6f} · "
            f"{stats['attempts']} attempt(s) · ttft {ttft} · {stats['model']}[/dim]"
        )


def run_turn(
    console: Console,
    agent: TextToSQLAgent,
    question: str,
    verbose: bool,
    consensus_n: int = 1,
    log_enabled: bool = True,
    ensemble: bool = False,
) -> None:
    """Drive one agent turn, rendering each pipeline stage as it happens.

    consensus_n=1 and ensemble=False (defaults) use the streaming agent.ask()
    path, unchanged from before these parameters existed. ensemble=True uses
    agent.ask_ensemble() (one candidate per model, voted); otherwise
    consensus_n>1 uses agent.ask_consensus() (N candidates of one model,
    voted). Both non-default modes skip streaming (candidates generate in
    parallel, non-streamed) and show a "consensus: k/N candidates agreed" line.

    Never lets an exception escape to the REPL — any unexpected error is
    shown as a single apologetic line so the prompt always comes back. Unless
    log_enabled is False, one JSON line summarizing the turn is appended to
    logs/queries.jsonl regardless of outcome (success, refusal, or failure).
    """
    turn_start = time.monotonic()
    log_record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "model": agent.model,
        "consensus_n": consensus_n,
        "ensemble": ensemble,
        "sql": None,
        "note": None,
        "row_count": None,
        "attempts": None,
        "consensus_agreement": None,
        "latency_s": None,
        "ttft_s": None,
        "cost_usd": None,
        "cached_tokens": None,
        "truncated": None,
        "status": "unknown",
    }

    if ensemble:
        console.print(f"[dim]{stage_tag(1, verbose)}Generating SQL (ensemble: {', '.join(MODELS.keys())})…[/dim]")
        events = agent.ask_ensemble(question)
    elif consensus_n > 1:
        console.print(f"[dim]{stage_tag(1, verbose)}Generating SQL (consensus N={consensus_n})…[/dim]")
        events = agent.ask_consensus(question, consensus_n)
    else:
        console.print(f"[dim]{stage_tag(1, verbose)}Generating SQL…[/dim]")
        events = agent.ask(question)

    sql_rendered_at: Optional[float] = None
    streamed_any = False
    pending_note: Optional[str] = None
    pending_sql: Optional[str] = None

    try:
        for kind, payload in events:
            now = time.monotonic()

            if kind == "delta":
                if not streamed_any:
                    streamed_any = True
                console.print(payload, end="", style="dim", markup=False, highlight=False)

            elif kind == "sql":
                sql, note = payload
                log_record["sql"], log_record["note"] = sql, note
                if streamed_any:
                    console.print()  # newline after the raw streamed tokens
                console.print(
                    Panel(Syntax(sql, "sql", theme="ansi_dark", word_wrap=True), title="SQL")
                )
                # UX contract order is SQL panel -> execution status -> results -> note,
                # so the note is held back and printed after the results table below.
                pending_note = note
                pending_sql = sql
                sql_rendered_at = now

            elif kind == "consensus":
                info = payload
                log_record["consensus_agreement"] = info["agreement"]
                console.print(
                    f"consensus: {info['agreeing']}/{info['n']} candidates agreed", style="dim"
                )
                if verbose:
                    short_by_full = {full: short for short, full in MODELS.items()}
                    for i, cand in enumerate(info["candidates"], start=1):
                        status = "ok" if cand["error"] is None else f"error: {cand['error']}"
                        model_label = short_by_full.get(cand.get("model"), cand.get("model", "?"))
                        console.print(
                            f"  candidate {i} [{model_label}] ({cand['elapsed_s']:.2f}s): {status}",
                            style="dim",
                            markup=False,
                            highlight=False,
                        )

            elif kind == "refusal":
                log_record["status"] = "refused"
                # payload is model output -- markup=False so it can't inject Rich
                # tags (fake links, fake styled "alerts") into the terminal.
                console.print(f"⚠ {payload}", style="yellow", markup=False, highlight=False)

            elif kind == "retry":
                attempt, error = payload
                # error is a verbatim sqlite message that can echo model-chosen
                # identifiers (e.g. "no such table: X") -- same markup=False reason.
                console.print(
                    f"⚠ Attempt {attempt} failed: {error} — retrying with error context…",
                    style="yellow",
                    markup=False,
                    highlight=False,
                )
                streamed_any = False

            elif kind == "rows":
                df, truncated = payload
                log_record["row_count"] = len(df)
                log_record["truncated"] = truncated
                log_record["status"] = "success"

                # Trust signal, shown on every successful query by default (not
                # behind --verbose): proof the guard actually ran, plus which real
                # schema tables the query touched (see extract_tables_used).
                tables = extract_tables_used(pending_sql, agent.table_names) if pending_sql else []
                safety_line = f"✓ read-only · tables: {', '.join(tables)}" if tables else "✓ read-only"
                console.print(
                    f"{stage_tag(2, verbose)}{safety_line}", style="green", markup=False, highlight=False
                )

                exec_s = now - sql_rendered_at if sql_rendered_at is not None else None
                if exec_s is not None:
                    console.print(
                        f"{stage_tag(3, verbose)}✓ Executed in {exec_s:.2f}s · {len(df)} rows",
                        style="green",
                    )
                else:
                    console.print(f"{stage_tag(3, verbose)}✓ {len(df)} rows", style="green")
                render_results_table(console, df)
                if truncated:
                    console.print(f"[dim]results truncated at {MAX_RESULT_ROWS:,} rows[/dim]")
                console.print(f"Answer: {summarize_sentence(df)}", style="bold", markup=False, highlight=False)
                if pending_note:
                    # pending_note is model output -- see markup=False note above.
                    console.print(f"note: {pending_note}", style="dim", markup=False, highlight=False)

            elif kind == "failure":
                log_record["status"] = "failed"
                console.print(f"✗ {payload}", style="red", markup=False, highlight=False)

            elif kind == "stats":
                log_record.update(
                    {
                        "attempts": payload["attempts"],
                        "ttft_s": payload["ttft_s"],
                        "latency_s": payload["total_s"],
                        "cost_usd": payload["cost_usd"],
                        "cached_tokens": payload["cached_tokens"],
                    }
                )
                render_stats(console, payload, verbose)

    except Exception as exc:  # last line of defense: no traceback ever reaches the terminal
        log_record["status"] = "error"
        console.print(f"[red]✗ Something went wrong handling that request: {exc}[/red]")

    finally:
        if log_record["latency_s"] is None:  # no "stats" event fired -- fall back to wall clock
            log_record["latency_s"] = time.monotonic() - turn_start
        if log_enabled:
            log_query(log_record)


def repl(
    console: Console,
    agent: TextToSQLAgent,
    schema_conn,
    verbose: bool,
    consensus_n: int = 1,
    log_enabled: bool = True,
    ensemble: bool = False,
) -> None:
    """Interactive read-eval-print loop: commands, follow-ups, and clean exit on EOF/Ctrl+C."""
    console.print('\nAsk a question, or type "help". [dim]Ctrl+D to exit.[/dim]\n')

    while True:
        try:
            question = console.input("[bold cyan]❯[/bold cyan] ").strip()
        except EOFError:
            console.print("\nGoodbye!")
            return
        except KeyboardInterrupt:
            console.print("\nGoodbye!")
            return

        if not question:
            continue  # EC-9: empty input just reprompts

        lowered = question.lower()
        if lowered in ("exit", "quit"):
            console.print("Goodbye!")
            return
        if lowered == "help":
            print_help(console)
            continue
        if lowered == "clear":
            agent.reset()
            console.print("[dim]Conversation history cleared.[/dim]")
            continue
        if lowered == "schema" or lowered.startswith("schema "):
            table = question.split(maxsplit=1)[1] if " " in question else None
            print_table_schema(schema_conn, table)
            continue

        try:
            run_turn(console, agent, question, verbose, consensus_n, log_enabled, ensemble)
        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted.[/dim]")

        console.print('[dim]Ask a follow-up (e.g. "now only for Brazil") or a new question.[/dim]\n')


def main() -> None:
    """Entry point for `uv run cli` / `python -m src.cli`: load env, build the agent, launch."""
    load_dotenv(".env.local")
    load_dotenv()

    args = parse_args()
    console = Console()

    try:
        agent = TextToSQLAgent(db_path=args.db, model=resolve_model(args.model))
    except KeyError:
        console.print(
            "[red]✗ FIREWORKS_API_KEY is not set. Add it to .env.local and try again.[/red]"
        )
        raise SystemExit(1)
    except FileNotFoundError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        raise SystemExit(1)

    if args.question:
        run_turn(console, agent, args.question, args.verbose, args.consensus, args.log, args.ensemble)
        return

    schema_conn = load_db(args.db)  # separate RW-capable connection, used only for `schema`
    print_banner(console, agent, args.db)
    repl(console, agent, schema_conn, args.verbose, args.consensus, args.log, args.ensemble)


if __name__ == "__main__":
    main()
