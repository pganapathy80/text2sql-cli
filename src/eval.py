"""Evaluation harness: runs the 10 dev questions through the agent (and an optional
naive baseline), scores each answer by execution match against gold SQL, and writes
two validation-evidence artifacts:

    dev_answers.json    -- the winning model's answers, in the data/dev_answers_example.json format
    results/eval_report.md -- per-question pass/fail + failure reasons, P50/TTFT
                              latency, cost/query, and an agent-vs-baseline comparison

Methodology, and why:

- **Execution match, not string match.** Two SQL strings that are byte-different can
  return identical rows (different join order, different alias names, `COUNT(*)` vs
  `COUNT(1)`); string comparison would fail all of those correct answers. Instead we
  execute both the agent's SQL and the gold SQL against the same read-only Chinook
  connection and compare the *result sets* — each row normalized to a tuple with
  numeric values rounded to 2dp, then compared as an order-independent multiset (row
  order and column order/naming are not part of the "correctness" contract for these
  questions).
- **Latency (P50) includes retries.** `TextToSQLAgent.ask()`'s `total_s` covers the
  whole turn — every retry round trip included. A P50 that only counted the fast path
  would be dishonest about what a user actually waits for; a question that needed one
  retry to succeed still took that long from the user's perspective.
- **Cost is reported conservatively.** `cost_usd` is `prompt_tokens x price_in +
  completion_tokens x price_out` with no discount for `cached_tokens`, even though
  Fireworks likely serves cached prefix tokens more cheaply. We report the observed
  `cached_tokens` count separately instead of guessing a discount rate, so the cost
  figure never overstates savings we haven't independently confirmed.
- **The baseline isolates our engineering as the variable.** It runs the exact same
  model (gpt-oss-120b) with the customer's literal prompt -- "Convert this question to
  SQL: {question}" -- no schema, no system prompt, no retry. Any accuracy delta between
  baseline and agent is attributable to schema grounding + the retry loop, not to a
  different or better model.
- **A known limitation, by design:** `ask()` only yields a `stats` event on a
  successful turn (this was locked in the agent.py contract). For questions where the
  agent fails or refuses, no token/cost/TTFT data is observable from outside `ask()` --
  only wall-clock latency (measured here) is available. This is called out explicitly
  in the report rather than papered over with a fabricated number.
- **Strict accuracy is the scored metric; semantic_match is a secondary, reported-
  only diagnostic.** `results_match()` (exact execution match) decides PASS/FAIL --
  that number is never adjusted. `semantic_match()` additionally asks a narrower
  question for reporting purposes: are the returned VALUES the same as gold once
  column order, a split-vs-concatenated name column, and extra unrequested ID
  columns are normalized away? A FAIL with `semantic_match=True` means "right data,
  wrong output shape" -- a genuinely different failure class from a wrong answer,
  and distinguishing the two is worth surfacing even though the headline number
  is the strict score.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from src.agent import (
    DEFAULT_MODEL,
    FIREWORKS_BASE_URL,
    MODEL_PRICES,
    MODELS,
    TextToSQLAgent,
    connect_readonly,
    extract_sql,
    is_select,
    normalize_value,
    reset_step_budget,
    row_tuples,
    summarize_result,
)

DEV_QUESTIONS_PATH = "data/dev_questions_with_answers.json"
DEV_ANSWERS_OUT = "dev_answers.json"  # repo root, the canonical answers file
DEFAULT_OUT_DIR = "results"
BASELINE_MODEL_SHORT = "gpt-oss-120b"
BASELINE_PROMPT_TEMPLATE = "Convert this question to SQL: {question}"


# --- Question loading ---------------------------------------------------------------


def load_questions(path: str, ids: Optional[set[str]]) -> list[dict]:
    """Load dev questions (with gold SQL/answers) and optionally filter to a --questions subset."""
    questions = json.loads(Path(path).read_text())
    if ids:
        questions = [q for q in questions if q["id"] in ids]
    return questions


# --- Result comparison ---------------------------------------------------------------
#
# row_tuples() (the row-normalization/canonicalization comparator) lives in
# agent.py now, not here -- ask_consensus() needs the exact same "when are two
# result sets the same" logic to group candidates for voting, so there is one
# implementation shared by both accuracy scoring and consensus voting.


def _diagnose_mismatch(question_id: str, agent_df: pd.DataFrame, gold_rows: list[tuple]) -> str:
    """Produce a one-line failure reason, special-casing known dataset hazards where a generic
    'results differ' message would obscure a near-miss that's really an interpretation choice.

    Scope note: this function only ever affects the human-readable failure-REASON
    string attached to a FAIL row. It never changes PASS/FAIL itself -- that verdict
    is decided exclusively by results_match()'s strict execution-match comparison,
    before this function is even called. The per-question-id cases below are
    specific to hazards observed in *this* 10-question dev set (q_005/q_007/q_010)
    and are not a general-purpose mismatch classifier; they would need to be
    generalized (e.g. structural diffing instead of hardcoded IDs) before reuse
    against a different question set.
    """
    if question_id == "q_005" and not agent_df.empty:
        # Gold concatenates FirstName || ' ' || LastName into one column; the agent may
        # legitimately return them as two adjacent columns instead.
        str_cols = [c for c in agent_df.columns if pd.api.types.is_string_dtype(agent_df[c])]
        if len(str_cols) >= 2:
            combined = agent_df[str_cols[0]].astype(str) + " " + agent_df[str_cols[1]].astype(str)
            gold_names = {str(row[0]) for row in gold_rows}
            if set(combined) & gold_names:
                return "formatting: name split vs concatenated (interpretation near-miss)"

    if question_id == "q_007" and agent_df.empty:
        return "date filter returned zero rows (likely wrong date expression)"

    if question_id == "q_010" and not agent_df.empty:
        gold_set = set(row_tuples(gold_rows))
        agent_set = set(row_tuples(agent_df.values.tolist()))
        if gold_set and gold_set.issubset(agent_set) and len(agent_set) > len(gold_set):
            return "boundary: likely >= vs > off-by-one"

    return f"results differ: {len(agent_df)} vs {len(gold_rows)} rows"


def results_match(
    question_id: str, agent_df: Optional[pd.DataFrame], gold_rows: list[tuple]
) -> tuple[bool, Optional[str]]:
    """Compare an agent result DataFrame to gold rows via execution match. Returns (passed, reason)."""
    if agent_df is None:
        return False, None  # caller fills in the reason from the failure/refusal message
    agent_norm = row_tuples(agent_df.values.tolist())
    gold_norm = row_tuples(gold_rows)
    if agent_norm == gold_norm:
        return True, None
    return False, _diagnose_mismatch(question_id, agent_df, gold_rows)


def semantic_match(agent_df: Optional[pd.DataFrame], gold_rows: list[tuple]) -> bool:
    """Lenient comparator for REPORTING only -- never changes strict pass/fail (that's
    results_match, the headline metric this never overrides). Answers a narrower
    question than "is this exactly right": are the VALUES semantically the same as
    gold, allowing for three specific shape differences that are not wrongness --
    (a) column order (each row compared as an unordered value signature, not a
    positional tuple), (b) a name split across two string columns where gold
    concatenates them, detected generically rather than by hardcoded question id,
    and (c) extra ID-like columns the question never asked for (dropped via a
    "column name ends with 'id'" heuristic before comparing).
    """
    if agent_df is None or agent_df.empty or not gold_rows:
        return False

    def row_signature(values: list) -> tuple:
        """Order-independent signature for one row: its values, normalized and sorted."""
        return tuple(sorted(str(normalize_value(v)) for v in values))

    gold_sigs = sorted(row_signature(row) for row in gold_rows)

    non_id_cols = [c for c in agent_df.columns if not str(c).lower().endswith("id")]
    working = agent_df[non_id_cols] if non_id_cols else agent_df
    if sorted(row_signature(row) for row in working.values.tolist()) == gold_sigs:
        return True

    str_cols = [c for c in working.columns if pd.api.types.is_string_dtype(working[c])]
    if len(str_cols) >= 2:
        combined = working[str_cols[0]].astype(str) + " " + working[str_cols[1]].astype(str)
        other_cols = [c for c in working.columns if c not in str_cols[:2]]
        combined_rows = [
            [combined.iloc[i]] + [working[c].iloc[i] for c in other_cols]
            for i in range(len(working))
        ]
        if sorted(row_signature(row) for row in combined_rows) == gold_sigs:
            return True

    return False


# --- Running the agent / baseline for one question ------------------------------------


def _empty_result(question: dict) -> dict:
    return {
        "id": question["id"],
        "question": question["question"],
        "tier": question["tier"],
        "sql": None,
        "note": None,
        "df": None,
        "truncated": False,
        "failure_reason": None,
        "attempts": 0,
        "total_s": None,
        "ttft_s": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "cost_usd": 0.0,
        "retries": 0,
        "consensus_agreement": None,
        "semantic_match": None,
    }


def run_agent_question(
    model_short: str, question: dict, db_path: str, consensus_n: int = 1, ensemble: bool = False
) -> dict:
    """Run one question through a fresh TextToSQLAgent (no history bleed between questions).

    consensus_n=1, ensemble=False (defaults) is the unmodified ask() path --
    byte-identical to before these parameters existed. ensemble=True routes
    through ask_ensemble() (one candidate per model); otherwise consensus_n>1
    routes through ask_consensus() (N candidates of one model). Both exist
    purely to let --consensus/--ensemble measure the opt-in modes; neither
    changes what a default (no-flag) eval run does.
    """
    agent = TextToSQLAgent(db_path=db_path, model=MODELS[model_short])
    result = _empty_result(question)

    start = time.monotonic()
    if ensemble:
        events = agent.ask_ensemble(question["question"])
    elif consensus_n <= 1:
        events = agent.ask(question["question"])
    else:
        events = agent.ask_consensus(question["question"], consensus_n)
    for kind, payload in events:
        if kind == "sql":
            result["sql"], result["note"] = payload
        elif kind == "retry":
            result["retries"] += 1
        elif kind == "consensus":
            result["consensus_agreement"] = payload["agreement"]
        elif kind in ("refusal", "failure"):
            result["failure_reason"] = payload
        elif kind == "rows":
            result["df"], result["truncated"] = payload
        elif kind == "stats":
            result.update(
                {
                    "attempts": payload["attempts"],
                    "total_s": payload["total_s"],
                    "ttft_s": payload["ttft_s"],
                    "prompt_tokens": payload["prompt_tokens"],
                    "completion_tokens": payload["completion_tokens"],
                    "cached_tokens": payload["cached_tokens"],
                    "cost_usd": payload["cost_usd"],
                }
            )

    if result["total_s"] is None:  # no "stats" event fired (failure/refusal) -- fall back to wall clock
        result["total_s"] = time.monotonic() - start
    return result


def _short_model_name(model_full: str) -> str:
    for short, full in MODELS.items():
        if full == model_full:
            return short
    return model_full


def run_baseline_question(
    client: OpenAI, model_full: str, ro_conn: sqlite3.Connection, question: dict
) -> dict:
    """Run one question through the customer's literal baseline prompt: no schema, no retry.

    Same extract_sql/is_select/execution path as the agent, so the only variable
    between baseline and agent results is the prompt + retry engineering.
    """
    result = _empty_result(question)
    result["attempts"] = 1

    start = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=model_full,
            messages=[
                {
                    "role": "user",
                    "content": BASELINE_PROMPT_TEMPLATE.format(question=question["question"]),
                }
            ],
            temperature=0,
            max_tokens=2048,
        )
    except Exception as exc:  # network/API error -- record and move on
        result["failure_reason"] = f"API error: {exc}"
        result["total_s"] = time.monotonic() - start
        return result

    result["total_s"] = time.monotonic() - start

    usage = response.usage
    if usage:
        result["prompt_tokens"] = usage.prompt_tokens
        result["completion_tokens"] = usage.completion_tokens
        details = getattr(usage, "prompt_tokens_details", None)
        result["cached_tokens"] = getattr(details, "cached_tokens", 0) or 0
        price_in, price_out = MODEL_PRICES.get(_short_model_name(model_full), (0.0, 0.0))
        result["cost_usd"] = (
            result["prompt_tokens"] * price_in + result["completion_tokens"] * price_out
        ) / 1_000_000

    text = response.choices[0].message.content or ""
    sql, note = extract_sql(text)
    result["sql"], result["note"] = sql, note

    if sql is None:
        result["failure_reason"] = "Could not extract SQL from baseline output."
        return result
    if not is_select(sql):
        result["failure_reason"] = "Refused: baseline generated a non-SELECT statement."
        return result

    reset_step_budget(ro_conn)  # ro_conn is reused across every question in the run (see
                                 # evaluate_question_result's docstring for why this matters)
    try:
        result["df"] = pd.read_sql_query(sql, ro_conn)
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        result["failure_reason"] = str(exc)

    return result


def evaluate_question_result(result: dict, gold_conn: sqlite3.Connection, gold_sql: str) -> dict:
    """Score a run's result against gold SQL (executed live) and attach status + failure reason.

    gold_conn (like the baseline's ro_conn) is a single connection reused across
    every question in the run, unlike run_agent_question's fresh-connection-per-
    question TextToSQLAgent. ATTACK-2's step-budget counter lives on the connection
    and is only reset by TextToSQLAgent.ask() before its own executions -- a shared,
    reused connection would otherwise accumulate VM steps across every prior
    question and could eventually trip the budget on a later, perfectly cheap
    query. reset_step_budget() here gives each gold-SQL execution its own fresh
    budget, and the try/except ensures one bad execution degrades that single
    question's score instead of taking down the whole run before any artifact
    (dev_answers.json, eval_report.md) gets written.
    """
    if result["df"] is None:
        result["status"] = "FAIL"
        result["match_reason"] = result["failure_reason"] or "no SQL executed"
        result["semantic_match"] = False
        return result

    reset_step_budget(gold_conn)
    try:
        gold_rows = gold_conn.execute(gold_sql).fetchall()
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        result["status"] = "FAIL"
        result["match_reason"] = f"gold SQL execution failed: {exc}"
        result["semantic_match"] = False
        return result

    matched, reason = results_match(result["id"], result["df"], gold_rows)
    result["status"] = "PASS" if matched else "FAIL"
    result["match_reason"] = reason
    # Secondary, lenient metric -- reported alongside the strict score, never
    # substituting for it. A PASS is trivially also a semantic match.
    result["semantic_match"] = matched or semantic_match(result["df"], gold_rows)
    return result


# --- Reporting -------------------------------------------------------------------------


def _summary(rows: list[dict]) -> dict:
    passed = sum(1 for r in rows if r["status"] == "PASS")
    semantic_passed = sum(1 for r in rows if r.get("semantic_match"))
    latencies = [r["total_s"] for r in rows if r["total_s"] is not None]
    ttfts = [r["ttft_s"] for r in rows if r.get("ttft_s") is not None]
    return {
        "n": len(rows),
        "passed": passed,
        "semantic_passed": semantic_passed,
        "p50_s": statistics.median(latencies) if latencies else float("nan"),
        "mean_ttft_s": statistics.mean(ttfts) if ttfts else float("nan"),
        "mean_cost_usd": statistics.mean(r["cost_usd"] for r in rows) if rows else 0.0,
        "total_cached_tokens": sum(r["cached_tokens"] for r in rows),
        "total_cost_usd": sum(r["cost_usd"] for r in rows),
    }


def _fmt_s(value: float) -> str:
    """Format a seconds value for the report, or '—' when there were no samples to average."""
    if value is None or math.isnan(value):
        return "—"
    return f"{value:.2f}s"


def _question_table(rows: list[dict]) -> str:
    lines = [
        "| Question | Tier | Status | Semantic | Attempts | Latency (s) | Failure reason |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        reason = "" if r["status"] == "PASS" else (r["match_reason"] or "")
        latency = f"{r['total_s']:.2f}" if r["total_s"] is not None else "n/a"
        semantic = "Y" if r.get("semantic_match") else "N"
        lines.append(
            f"| {r['id']}: {r['question']} | {r['tier']} | {r['status']} | {semantic} | "
            f"{r['attempts']} | {latency} | {reason} |"
        )
    return "\n".join(lines)


def render_report(
    results_by_model: dict[str, list[dict]],
    baseline_rows: Optional[list[dict]],
    dev_answers_source: str,
    n_questions: int,
) -> str:
    """Build the markdown eval report: per-model detail, summary stats, and a baseline comparison."""
    sections = [
        "# Evaluation Report — text-to-SQL agent\n",
        f"Ran {n_questions} dev question(s) against "
        f"{', '.join(results_by_model.keys())}"
        + (" and a naive baseline." if baseline_rows else "."),
        f"\n**`{DEV_ANSWERS_OUT}` is generated from `{dev_answers_source}` "
        "(the shipped CLI default model, not necessarily this run's highest-accuracy "
        "model -- see the per-model table below for how each model scored this run).**\n",
    ]

    all_groups: list[tuple[str, list[dict]]] = list(results_by_model.items())
    if baseline_rows:
        all_groups.append((f"baseline ({BASELINE_MODEL_SHORT})", baseline_rows))

    for name, rows in all_groups:
        s = _summary(rows)
        sections.append(f"## {name}\n")
        sections.append(_question_table(rows))
        sections.append(
            f"\n**Summary:** accuracy {s['passed']}/{s['n']} (strict) · "
            f"semantic match {s['semantic_passed']}/{s['n']} (right data, allows shape "
            f"differences -- see module docstring; never the scored metric) · "
            f"P50 latency {_fmt_s(s['p50_s'])} (retry-inclusive) · "
            f"mean TTFT {_fmt_s(s['mean_ttft_s'])} · "
            f"mean cost/query ${s['mean_cost_usd']:.6f} · "
            f"cached_tokens observed: {s['total_cached_tokens']}\n"
        )

    if baseline_rows:
        sections.append("## Agent vs. baseline\n")
        sections.append("| Model | Accuracy | P50 latency (s) | Mean cost/query |")
        sections.append("|---|---|---|---|")
        for name, rows in all_groups:
            s = _summary(rows)
            sections.append(
                f"| {name} | {s['passed']}/{s['n']} | {_fmt_s(s['p50_s'])} | ${s['mean_cost_usd']:.6f} |"
            )
        sections.append("")

    total_spend = sum(_summary(rows)["total_cost_usd"] for _, rows in all_groups)
    sections.append(
        f"**Cumulative spend this run:** ${total_spend:.6f} "
        "(conservative estimate; failed/refused turns' retry cost is not observable "
        "via `ask()`'s stats event and is under-counted here — see module docstring)."
    )

    return "\n".join(sections) + "\n"


def write_dev_answers(rows: list[dict], path: Path) -> None:
    """Write dev_answers.json in the required {"q_NNN": {"sql", "answer"}} format."""
    payload = {}
    for r in rows:
        answer = summarize_result(r["df"]) if r["df"] is not None else f"ERROR: {r['failure_reason']}"
        payload[r["id"]] = {"sql": r["sql"] or "", "answer": answer}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


# --- CLI -----------------------------------------------------------------------------


def demo_retry(model_short: str = BASELINE_MODEL_SHORT, db_path: str = "data/Chinook.db") -> bool:
    """Reproducible, deterministic demonstration that the bounded self-correction
    retry path (US-2) actually executes -- not just that it's implemented.

    Why this exists: all 40 rows across the real eval run succeed on attempt 1 --
    schema grounding is good enough that no dev question organically triggers a
    retry, which means the eval report alone has no evidence the retry path works.
    This is that evidence, engineered to be reproducible on every run regardless of
    model behavior: the connection's `execute` is wrapped so ONLY the very first
    call is silently redirected to a query referencing a nonexistent column,
    forcing a real sqlite3.OperationalError. Every later call -- including the
    corrected retry -- goes through unmodified. So the "injection" only guarantees
    attempt 1 fails; everything downstream (the real error text fed back to the
    model, the real second API call, the real corrected execution, the real
    MAX_ATTEMPTS bookkeeping) is TextToSQLAgent.ask()'s unmodified retry loop,
    exercised end-to-end and observed through its normal event stream.

    Returns True if the retry path was observed to recover (a "rows" event
    followed the "retry" event), False otherwise.
    """
    print(f"=== Retry demonstration ({model_short}) ===")
    agent = TextToSQLAgent(db_path=db_path, model=MODELS[model_short])

    real_execute = agent.conn.execute
    forced = {"done": False}

    def flaky_execute(sql: str, *args: Any, **kwargs: Any):
        """Redirect only the first call to a broken query; every later call runs unmodified."""
        if not forced["done"]:
            forced["done"] = True
            print("  (injecting a broken query on attempt 1: 'SELECT NonExistentColumnXYZ FROM Artist')")
            return real_execute("SELECT NonExistentColumnXYZ FROM Artist")
        return real_execute(sql, *args, **kwargs)

    agent.conn.execute = flaky_execute  # type: ignore[method-assign]

    saw_retry = False
    recovered = False
    for kind, payload in agent.ask("How many artists are there in total?"):
        if kind == "delta":
            continue
        print(f"  [{kind}] {payload}")
        if kind == "retry":
            saw_retry = True
        if kind == "rows" and saw_retry:
            recovered = True

    agent.conn.execute = real_execute  # type: ignore[method-assign]

    print(
        "=== Retry demonstration "
        + ("PASSED: retry fired and the corrected query succeeded." if recovered else "FAILED: no successful recovery observed.")
        + " ==="
    )
    return recovered


def parse_args() -> argparse.Namespace:
    """Parse eval.py's CLI flags: models, question filter, output dir, baseline, demo/opt-in modes."""
    parser = argparse.ArgumentParser(description="Run the text-to-SQL eval harness.")
    parser.add_argument(
        "--models",
        default=",".join(MODELS.keys()),
        help=f"comma-separated short model names to run (default: all of {list(MODELS.keys())}).",
    )
    parser.add_argument(
        "--questions",
        default=None,
        help="comma-separated question ids to run (default: all 10). Useful for smoke tests.",
    )
    parser.add_argument("--db", default="data/Chinook.db", help="path to the SQLite database.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="directory for eval_report.md.")
    parser.add_argument(
        "--baseline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"also run the naive baseline on {BASELINE_MODEL_SHORT} (default: on; use --no-baseline to skip).",
    )
    parser.add_argument(
        "--demo-retry",
        action="store_true",
        help="run a standalone, reproducible demonstration of the retry path (US-2) and exit; "
        "does not run the full eval or touch results/eval_report.md or dev_answers.json.",
    )
    parser.add_argument(
        "--consensus",
        type=int,
        default=1,
        metavar="N",
        help="run each question through ask_consensus(question, N) instead of ask() (default: 1, "
        "the unmodified single-call path). For measuring the self-consistency mode, not for "
        "changing default eval runs.",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="run each question through ask_ensemble() (one candidate per model) instead of "
        "ask(). Overrides --consensus if both are passed. For measuring the cross-model mode.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for `python -m src.eval`: run the harness (or --demo-retry) and write reports."""
    load_dotenv(".env.local")
    load_dotenv()

    args = parse_args()

    if args.demo_retry:
        ok = demo_retry(db_path=args.db)
        sys.exit(0 if ok else 1)

    model_shorts = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in model_shorts:
        if m not in MODELS:
            print(f"Unknown model '{m}'. Choices: {list(MODELS.keys())}", file=sys.stderr)
            sys.exit(1)

    ids_filter = {q.strip() for q in args.questions.split(",")} if args.questions else None
    questions = load_questions(DEV_QUESTIONS_PATH, ids_filter)
    if not questions:
        print("No questions matched --questions filter.", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_conn = connect_readonly(args.db)

    results_by_model: dict[str, list[dict]] = {}
    for model_short in model_shorts:
        print(f"Running model: {model_short} ({len(questions)} question(s))...")
        rows = []
        for q in questions:
            r = run_agent_question(
                model_short, q, args.db, consensus_n=args.consensus, ensemble=args.ensemble
            )
            r = evaluate_question_result(r, gold_conn, q["gold_sql"])
            reason = f" — {r['match_reason']}" if r["status"] != "PASS" else ""
            print(f"  {q['id']}: {r['status']}{reason}")
            rows.append(r)
        results_by_model[model_short] = rows

    baseline_rows: Optional[list[dict]] = None
    if args.baseline:
        print(f"Running baseline ({BASELINE_MODEL_SHORT}, {len(questions)} question(s))...")
        client = OpenAI(api_key=os.environ["FIREWORKS_API_KEY"], base_url=FIREWORKS_BASE_URL)
        baseline_conn = connect_readonly(args.db)
        baseline_rows = []
        for q in questions:
            r = run_baseline_question(client, MODELS[BASELINE_MODEL_SHORT], baseline_conn, q)
            r = evaluate_question_result(r, gold_conn, q["gold_sql"])
            reason = f" — {r['match_reason']}" if r["status"] != "PASS" else ""
            print(f"  {q['id']}: {r['status']}{reason}")
            baseline_rows.append(r)

    winner = max(
        results_by_model,
        key=lambda m: (
            sum(1 for r in results_by_model[m] if r["status"] == "PASS"),
            -statistics.median(r["total_s"] for r in results_by_model[m]),
        ),
    )

    # dev_answers.json is ALWAYS generated from DEFAULT_MODEL, never from whichever
    # model happened to score highest this particular run. A reviewer who runs
    # `uv run cli` (no --model flag) gets DEFAULT_MODEL; dev_answers.json must
    # reproduce exactly that, not a different, better-scoring model from one eval
    # session -- otherwise the shipped answers file and the shipped CLI default
    # would silently disagree with each other.
    default_short = next((short for short, full in MODELS.items() if full == DEFAULT_MODEL), None)
    if default_short in results_by_model:
        dev_answers_source = default_short
    else:
        dev_answers_source = winner
        print(
            f"WARNING: default model '{default_short}' was not included in --models; "
            f"dev_answers.json falls back to this run's winner '{winner}' instead."
        )

    # dev_answers.json respects --out-dir the same way eval_report.md does: only a
    # run targeting the default out-dir (i.e. the real canonical run) writes the
    # repo-root file. Scratch/test runs (--out-dir something-else) write
    # their own copy alongside their report instead, so an exploratory run can
    # never silently clobber the shipped dev_answers.json.
    is_canonical_run = out_dir == Path(DEFAULT_OUT_DIR)
    dev_answers_path = Path(DEV_ANSWERS_OUT) if is_canonical_run else out_dir / DEV_ANSWERS_OUT
    write_dev_answers(results_by_model[dev_answers_source], dev_answers_path)

    report_text = render_report(results_by_model, baseline_rows, dev_answers_source, len(questions))
    report_path = out_dir / "eval_report.md"
    report_path.write_text(report_text)

    print()
    print(report_text)
    print(
        f"Wrote {report_path} and {dev_answers_path} "
        f"(dev_answers.json source: {dev_answers_source}, this run's highest-accuracy model: {winner})"
    )
    if not is_canonical_run:
        print(f"(--out-dir was not the default '{DEFAULT_OUT_DIR}' -- the canonical {DEV_ANSWERS_OUT} was NOT touched.)")


if __name__ == "__main__":
    main()
