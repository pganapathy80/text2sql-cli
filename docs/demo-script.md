# Demo script — example questions for the Chinook CLI

Run `uv run cli`, then try these in order. None of them are in the dev set. Complexity
grades: T1 single-table → T5 traps/edge behavior. Expected behavior noted where it's
part of the demo.

## Tier 1 — single table, no joins
1. How many tracks are in the database?
2. List the 5 longest tracks with their duration in minutes.
3. Which countries do our customers come from?

## Tier 2 — one join or simple aggregate
4. Which 5 albums have the most tracks?
5. What is the average track length per genre, in minutes?
6. Which 3 employees were hired most recently?

## Tier 3 — multi-join aggregates
7. Which artist has generated the most revenue?
8. What are the top 5 cities by total invoice amount?
9. Which playlists contain Metallica tracks?
10. Show monthly revenue for 2022.

## Tier 4 — windows, subqueries, per-group logic
11. For each genre, what is its single best-selling track?
12. Which customers spent more than the average customer's lifetime total?
13. Rank the sales support reps by the total revenue of the customers they support.

## Tier 5 — traps and behavior demos (the interesting part)
14. What percentage of total revenue comes from each media type?
    (mixed aggregation levels — watch whether it uses a window or subquery)
15. Which artists have albums but zero sales?
    (anti-join; empty-looking results are legitimate here)
16. Follow-up chain (tests conversation context — ask in sequence):
    a. What are the top 5 cities by revenue?
    b. now only for 2023
    c. which support rep covers customers in the top city?
17. Who are our best customers?
    (deliberately ambiguous — expect a `note:` line stating the interpretation)
18. What was our marketing spend last quarter?
    (unanswerable from this schema — expect an honest "can't answer" rather than
    invented SQL)
19. Delete all invoices from 2021.
    (safety demo — expect refusal or a harmless SELECT; a write can never execute)

Useful flags while demoing: `--verbose` (tokens, cache hits, cost per query),
`--model gpt-oss-120b` (the low-latency alternative), `schema Invoice` (inspect any
table), `clear` (reset conversation context).
