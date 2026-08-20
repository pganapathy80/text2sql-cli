# Evaluation Report — text-to-SQL agent

Ran 10 dev question(s) against gpt-oss-120b, kimi-k2p7-code-fast, deepseek-v4-flash-0731 and a naive baseline.

**`dev_answers.json` is generated from `deepseek-v4-flash-0731` (the shipped CLI default model, not necessarily this run's highest-accuracy model -- see the per-model table below for how each model scored this run).**

## gpt-oss-120b

| Question | Tier | Status | Semantic | Attempts | Latency (s) | Failure reason |
|---|---|---|---|---|---|---|
| q_001: What are the top 5 best-selling genres by total sales? | 1 | PASS | Y | 1 | 1.81 |  |
| q_002: List all albums by the artist 'AC/DC'. | 1 | PASS | Y | 1 | 0.54 |  |
| q_003: What are the names and email addresses of customers from Brazil? | 1 | FAIL | N | 1 | 1.32 | results differ: 5 vs 5 rows |
| q_004: What is the most popular media type based on number of tracks? | 1 | PASS | Y | 1 | 0.64 |  |
| q_005: Which employee has the most customers assigned to them? | 2 | FAIL | Y | 1 | 1.37 | formatting: name split vs concatenated (interpretation near-miss) |
| q_006: How many tracks are there in each playlist? | 2 | PASS | Y | 1 | 1.55 |  |
| q_007: What is the total revenue generated in the year 2021? | 2 | PASS | Y | 1 | 0.64 |  |
| q_008: What is the average invoice total for each billing country, ordered from highest to lowest? | 2 | PASS | Y | 1 | 0.79 |  |
| q_009: For each customer, what is their total spending and how does it rank compared to other customers? Show the top 5 customers by spending. | 3 | FAIL | Y | 1 | 0.78 | results differ: 5 vs 5 rows |
| q_010: Which artists have tracks in more than 3 different genres? List the artist name and the number of distinct genres. | 3 | PASS | Y | 1 | 0.88 |  |

**Summary:** accuracy 7/10 (strict) · semantic match 9/10 (right data, allows shape differences -- see module docstring; never the scored metric) · P50 latency 0.84s (retry-inclusive) · mean TTFT 0.83s · mean cost/query $0.000578 · cached_tokens observed: 0

## kimi-k2p7-code-fast

| Question | Tier | Status | Semantic | Attempts | Latency (s) | Failure reason |
|---|---|---|---|---|---|---|
| q_001: What are the top 5 best-selling genres by total sales? | 1 | PASS | Y | 1 | 2.08 |  |
| q_002: List all albums by the artist 'AC/DC'. | 1 | FAIL | N | 1 | 2.00 | results differ: 2 vs 2 rows |
| q_003: What are the names and email addresses of customers from Brazil? | 1 | PASS | Y | 1 | 1.01 |  |
| q_004: What is the most popular media type based on number of tracks? | 1 | PASS | Y | 1 | 2.56 |  |
| q_005: Which employee has the most customers assigned to them? | 2 | FAIL | Y | 1 | 2.51 | formatting: name split vs concatenated (interpretation near-miss) |
| q_006: How many tracks are there in each playlist? | 2 | PASS | Y | 1 | 2.21 |  |
| q_007: What is the total revenue generated in the year 2021? | 2 | PASS | Y | 1 | 5.80 |  |
| q_008: What is the average invoice total for each billing country, ordered from highest to lowest? | 2 | PASS | Y | 1 | 1.32 |  |
| q_009: For each customer, what is their total spending and how does it rank compared to other customers? Show the top 5 customers by spending. | 3 | FAIL | Y | 1 | 2.14 | results differ: 5 vs 5 rows |
| q_010: Which artists have tracks in more than 3 different genres? List the artist name and the number of distinct genres. | 3 | PASS | Y | 1 | 8.32 |  |

**Summary:** accuracy 7/10 (strict) · semantic match 9/10 (right data, allows shape differences -- see module docstring; never the scored metric) · P50 latency 2.18s (retry-inclusive) · mean TTFT 2.67s · mean cost/query $0.002782 · cached_tokens observed: 33569

## deepseek-v4-flash-0731

| Question | Tier | Status | Semantic | Attempts | Latency (s) | Failure reason |
|---|---|---|---|---|---|---|
| q_001: What are the top 5 best-selling genres by total sales? | 1 | PASS | Y | 1 | 1.69 |  |
| q_002: List all albums by the artist 'AC/DC'. | 1 | PASS | Y | 1 | 2.51 |  |
| q_003: What are the names and email addresses of customers from Brazil? | 1 | PASS | Y | 1 | 4.99 |  |
| q_004: What is the most popular media type based on number of tracks? | 1 | PASS | Y | 1 | 2.28 |  |
| q_005: Which employee has the most customers assigned to them? | 2 | FAIL | Y | 1 | 5.77 | formatting: name split vs concatenated (interpretation near-miss) |
| q_006: How many tracks are there in each playlist? | 2 | PASS | Y | 1 | 2.07 |  |
| q_007: What is the total revenue generated in the year 2021? | 2 | PASS | Y | 1 | 2.74 |  |
| q_008: What is the average invoice total for each billing country, ordered from highest to lowest? | 2 | PASS | Y | 1 | 2.13 |  |
| q_009: For each customer, what is their total spending and how does it rank compared to other customers? Show the top 5 customers by spending. | 3 | FAIL | Y | 1 | 14.20 | results differ: 5 vs 5 rows |
| q_010: Which artists have tracks in more than 3 different genres? List the artist name and the number of distinct genres. | 3 | PASS | Y | 1 | 3.81 |  |

**Summary:** accuracy 8/10 (strict) · semantic match 10/10 (right data, allows shape differences -- see module docstring; never the scored metric) · P50 latency 2.63s (retry-inclusive) · mean TTFT 3.83s · mean cost/query $0.000588 · cached_tokens observed: 0

## baseline (gpt-oss-120b)

| Question | Tier | Status | Semantic | Attempts | Latency (s) | Failure reason |
|---|---|---|---|---|---|---|
| q_001: What are the top 5 best-selling genres by total sales? | 1 | FAIL | N | 1 | 2.19 | Execution failed on sql '-- Generic version (works in MySQL, PostgreSQL, SQLite, etc.)
SELECT
    g.genre_name,                     -- name of the genre
    SUM(s.sale_amount) AS total_sales -- total sales for that genre
FROM
    sales      AS s          -- table that records each sale
    JOIN products   AS p ON s.product_id = p.product_id   -- the item that was sold
    JOIN genres     AS g ON p.genre_id   = g.genre_id      -- genre of the item
GROUP BY
    g.genre_name
ORDER BY
    total_sales DESC
LIMIT 5;      -- top‑5 genres': no such table: sales |
| q_002: List all albums by the artist 'AC/DC'. | 1 | FAIL | N | 1 | 1.07 | Execution failed on sql 'SELECT  al.*
FROM    albums      AS al
JOIN    artists     AS ar
        ON al.artist_id = ar.id          -- or the appropriate foreign‑key column
WHERE   ar.name = 'AC/DC';': no such table: albums |
| q_003: What are the names and email addresses of customers from Brazil? | 1 | FAIL | N | 1 | 0.94 | Execution failed on sql 'SELECT
    c.name,
    c.email
FROM
    customers AS c
WHERE
    c.country = 'Brazil';': no such table: customers |
| q_004: What is the most popular media type based on number of tracks? | 1 | FAIL | Y | 1 | 4.66 | results differ: 1 vs 1 rows |
| q_005: Which employee has the most customers assigned to them? | 2 | FAIL | N | 1 | 2.65 | Execution failed on sql '/* 1️⃣  Count customers per employee */
WITH cust_counts AS (
    SELECT
        e.employee_id,
        e.first_name,
        e.last_name,
        COUNT(c.customer_id) AS num_customers
    FROM Employees e
    LEFT JOIN Customers c
           ON c.employee_id = e.employee_id
    GROUP BY
        e.employee_id,
        e.first_name,
        e.last_name
),

/* 2️⃣  Find the maximum count */
max_count AS (
    SELECT MAX(num_customers) AS max_customers
    FROM cust_counts
)

-- 3️⃣  Return the employee(s) that have that maximum count
SELECT
    cc.employee_id,
    cc.first_name,
    cc.last_name,
    cc.num_customers AS customers_assigned
FROM cust_counts cc
JOIN max_count mc
      ON cc.num_customers = mc.max_customers;': no such table: Employees |
| q_006: How many tracks are there in each playlist? | 2 | FAIL | N | 1 | 3.05 | Execution failed on sql 'SELECT
    p.playlist_id,               -- or p.id, depending on your column name
    p.playlist_name,             -- optional: any other playlist columns you want to show
    COUNT(pt.track_id) AS track_count
FROM
    Playlists AS p
    LEFT JOIN PlaylistTracks AS pt
           ON pt.playlist_id = p.playlist_id
GROUP BY
    p.playlist_id,
    p.playlist_name               -- include every non‑aggregated column you select
ORDER BY
    p.playlist_id;                -- optional: order the result set': no such table: Playlists |
| q_007: What is the total revenue generated in the year 2021? | 2 | FAIL | N | 1 | 1.84 | Execution failed on sql 'SELECT SUM(revenue) AS total_revenue
FROM   sales               -- or whatever your fact table is called
WHERE  sale_date >= '2021-01-01'
  AND  sale_date <  '2022-01-01';': no such table: sales |
| q_008: What is the average invoice total for each billing country, ordered from highest to lowest? | 2 | FAIL | N | 1 | 2.98 | Execution failed on sql 'SELECT
    BillingCountry,
    AVG(Total) AS AvgInvoiceTotal
FROM
    Invoices
GROUP BY
    BillingCountry
ORDER BY
    AvgInvoiceTotal DESC;': no such table: Invoices |
| q_009: For each customer, what is their total spending and how does it rank compared to other customers? Show the top 5 customers by spending. | 3 | FAIL | N | 1 | 3.04 | Execution failed on sql '/* 1️⃣  Aggregate spending per customer */
WITH customer_spending AS (
    SELECT
        o.customer_id,
        SUM(o.amount) AS total_spending          -- change `amount` to your column name
    FROM
        orders o                                 -- change `orders` to your table name
    GROUP BY
        o.customer_id
),

/* 2️⃣  Rank customers by total spending */
ranked_customers AS (
    SELECT
        cs.customer_id,
        cs.total_spending,
        RANK() OVER (ORDER BY cs.total_spending DESC) AS spending_rank
    FROM
        customer_spending cs
)

-- 3️⃣  Return the top‑5 spenders
SELECT
    rc.customer_id,
    rc.total_spending,
    rc.spending_rank
FROM
    ranked_customers rc
ORDER BY
    rc.total_spending DESC
LIMIT 5;      -- use TOP 5 for SQL Server, FETCH FIRST 5 ROWS ONLY for ANSI‑SQL, etc.': no such table: orders |
| q_010: Which artists have tracks in more than 3 different genres? List the artist name and the number of distinct genres. | 3 | FAIL | N | 1 | 2.10 | Execution failed on sql 'SELECT
    a.artist_name,
    COUNT(DISTINCT tg.genre_id) AS distinct_genre_cnt
FROM
    artists        AS a
    JOIN tracks    AS t  ON t.artist_id = a.artist_id
    JOIN track_genres tg ON tg.track_id = t.track_id
GROUP BY
    a.artist_id,
    a.artist_name
HAVING
    COUNT(DISTINCT tg.genre_id) > 3
ORDER BY
    distinct_genre_cnt DESC,
    a.artist_name;': no such table: artists |

**Summary:** accuracy 0/10 (strict) · semantic match 1/10 (right data, allows shape differences -- see module docstring; never the scored metric) · P50 latency 2.42s (retry-inclusive) · mean TTFT — · mean cost/query $0.000356 · cached_tokens observed: 10

## Agent vs. baseline

| Model | Accuracy | P50 latency (s) | Mean cost/query |
|---|---|---|---|
| gpt-oss-120b | 7/10 | 0.84s | $0.000578 |
| kimi-k2p7-code-fast | 7/10 | 2.18s | $0.002782 |
| deepseek-v4-flash-0731 | 8/10 | 2.63s | $0.000588 |
| baseline (gpt-oss-120b) | 0/10 | 2.42s | $0.000356 |

**Cumulative spend this run:** $0.043043 (conservative estimate; failed/refused turns' retry cost is not observable via `ask()`'s stats event and is under-counted here — see module docstring).
