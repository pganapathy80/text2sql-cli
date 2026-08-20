# Scaling Playbook — Text-to-SQL Beyond the PoC

A reference for taking the PoC further: it deliberately ships the simplest tier of
each ladder; this doc is the "what changes at scale" answer, with thresholds and trade-offs.

## 1. Schema-scaling ladder (how the model knows the DB)

| Tier | Approach | Works up to | Latency cost | Failure modes |
|---|---|---|---|---|
| 1 (PoC) | Full DDL + sample rows in system prompt | ~30–50 tables | none — and prefix-cached after query 1 | none new |
| 2 | Schema linking: compact table index always in prompt (name + 1-line description); retrieve full DDL only for relevant tables via embeddings or a cheap LLM pre-pass | ~50–1,000 tables | +1 retrieval step (~100–300ms embeddings, ~500ms+ LLM pre-pass) | wrong-table retrieval → confidently wrong SQL; needs retrieval eval |
| 3 | Tool-calling exploration: agent gets `list_tables` / `describe_table` / `sample_rows` tools, explores on demand | any size, unknown DBs ("point at any database") | +1–3 round trips (seconds) | budget runaway; needs tool-call limits |

**Migration path from the PoC:** schema assembly is isolated behind `build_schema_context()`.
Tier 2 replaces that one function (index + retriever); the agent loop doesn't change. Tier 3
changes the loop (tool-calling) — bigger lift, justify only when customers connect unknown DBs.

**Also on this ladder (orthogonal, often bigger wins than retrieval):**
- **Semantic layer / curated views** — expose `vw_revenue_by_month` instead of raw 500-table
  chaos; the enterprise-BI answer, turns tier-2 problems back into tier-1.
- **Column descriptions + business glossary** in the index ("`ttl_amt` = invoice total in USD")
  — retrieval and generation both improve more from good metadata than from better models.
- **Query-log few-shots** — retrieve similar past (question → SQL) pairs into the prompt;
  compounds as usage grows.

## 2. Tiering router (cost/latency at 30k queries/day)

**Idea:** most BI questions are tier-1 simple. Send everything to a cheap fast model first;
escalate only on failure.

```
question → cheap model (e.g. gpt-oss-120b, ~$0.0003/q)
         → execute → ok? done (happy path: 1 call, <1.5s)
         → error → retry once with error context (same model)
         → still failing → escalate to strong model (e.g. kimi-k2p7-code / deepseek-v4-pro)
```

- **Escalation trigger is deterministic** (execution failure), not a learned classifier —
  no extra latency on the happy path, no classifier to train or maintain.
- **Cost math:** if 90% resolve at the cheap tier, blended cost ≈ 0.9×$0.0003 + 0.1×$0.002
  ≈ **$0.0005/query → ~$15/day at 30k queries** — vs frontier-proprietary pricing at
  ~50–100× that.
- **Upgrade later:** add an upfront complexity classifier only if data shows hard questions
  wasting the cheap tier's retry budget; measure first (the eval harness logs per-question
  retries, which is exactly the data needed).

## 3. When does multi-agent earn its place?

The PoC's stance: the **database is a free, perfect critic** — generate → execute → retry
beats generator + LLM-verifier at this scale (deterministic, instant, no extra cost).
Add specialized stages only when a measured failure mode demands them:

| Symptom (measured) | Stage to add |
|---|---|
| Wrong tables retrieved at tier 2 | Dedicated schema-linking pass with its own eval |
| Valid SQL, wrong semantics (eval catches, execution doesn't) | LLM result-sanity critic (async/sampled, not inline) |
| Ambiguous questions mis-guessed | Clarify-or-guess policy stage (ask only when confidence low) |
| Users want narrative answers | Summarizer stage on top of result rows |

Rule: every inline stage costs latency against a 3s budget — prefer deterministic checks
inline, LLM checks offline/sampled.

## 4. Production hardening checklist (beyond PoC scope)

- Read-only enforcement at the **connection level** (SQLite `PRAGMA query_only` / DB role
  permissions in Postgres/MySQL), not just SQL-text guards.
- Query timeouts + row caps server-side; cost caps per user/day.
- Multi-dialect: dialect adapter per connection string (SQLite → Postgres/MySQL/Snowflake);
  dialect goes in the prompt, eval re-runs per dialect.
- PII/privacy: open-weight models can be self-hosted or run on dedicated Fireworks
  deployments — customer data need not leave their boundary. Key GitLab selling point.
- Continuous eval: grow the gold set from real usage (thumbs-down → labeled eval case);
  regression-gate model/prompt changes on it.
