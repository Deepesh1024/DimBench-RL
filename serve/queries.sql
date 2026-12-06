-- Monitoring queries over the request log (Postgres / Neon). Each row of `requests` is one served request.

-- Latency and answer rate per run and concurrency level
SELECT run_id, mode, concurrency, count(*) AS n,
       percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms) AS p50_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms,
       avg((parsed IS NOT NULL)::int) AS answered,
       avg(correct::int) AS accuracy,
       count(*) FILTER (WHERE error IS NOT NULL) AS errors
FROM requests GROUP BY 1, 2, 3 ORDER BY 1, 3;

-- Where it fails: accuracy and unanswered rate by question type and drawing style
SELECT split, kind, count(*) AS n, avg(correct::int) AS accuracy,
       avg((parsed IS NULL)::int) AS unanswered, avg(completion_tokens) AS mean_tokens
FROM requests GROUP BY 1, 2 ORDER BY accuracy;

-- Outputs that hit the token limit without an answer (the repetition-loop failure)
SELECT split, idx, kind, completion_tokens, right(output, 200) AS tail
FROM requests WHERE parsed IS NULL AND completion_tokens >= 256 LIMIT 20;

-- Same drawing answered differently across runs (non-determinism under batching)
SELECT image_sha256, count(DISTINCT parsed) AS distinct_answers
FROM requests GROUP BY 1 HAVING count(DISTINCT parsed) > 1;
