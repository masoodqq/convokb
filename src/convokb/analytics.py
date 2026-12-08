"""Ad-hoc analytics directly on the data lake with DuckDB (no warehouse load needed).
DuckDB reads the Parquet files in place - locally or on S3 via the httpfs extension."""
from __future__ import annotations

import duckdb

QUERIES = {
    "agent_talk_ratio": """
        -- Share of talk time by agent vs customer, per agent (from silver utterances)
        WITH u AS (SELECT * FROM read_parquet('{lake}/silver/utterances/*/*.parquet', hive_partitioning=1)),
             latest AS (SELECT * FROM u QUALIFY row_number() OVER (PARTITION BY utterance_id ORDER BY run_id DESC) = 1),
             c AS (SELECT * FROM read_parquet('{lake}/gold/fact_call/*/*.parquet', hive_partitioning=1)
                   QUALIFY row_number() OVER (PARTITION BY call_id ORDER BY run_id DESC) = 1)
        SELECT c.agent_id,
               count(DISTINCT c.call_id) AS calls,
               round(sum(CASE WHEN speaker='agent' THEN end_sec-start_sec END)
                     / sum(end_sec-start_sec), 2) AS agent_talk_ratio,
               round(avg(CASE WHEN speaker='customer' THEN latest.sentiment END), 3) AS avg_customer_sentiment
        FROM latest JOIN c USING (call_id)
        GROUP BY 1 ORDER BY calls DESC""",
    "intent_summary": """
        WITH c AS (SELECT * FROM read_parquet('{lake}/gold/fact_call/*/*.parquet', hive_partitioning=1)
                   QUALIFY row_number() OVER (PARTITION BY call_id ORDER BY run_id DESC) = 1)
        SELECT intent, count(*) AS calls, round(avg(duration_sec),1) AS avg_duration_sec,
               round(avg(customer_sentiment),3) AS avg_sentiment,
               round(avg(sentiment_shift),3) AS avg_sentiment_shift,
               round(avg(CASE WHEN resolved THEN 1 ELSE 0 END),2) AS resolution_rate
        FROM c GROUP BY 1 ORDER BY calls DESC""",
    "lake_inventory": """
        SELECT split_part(file, '/', -4) AS layer, split_part(file, '/', -3) AS dataset, count(*) AS files
        FROM glob('{lake}/*/*/*/*.parquet') GROUP BY 1, 2 ORDER BY 1, 2""",
}


def run(lake_root: str, name: str):
    sql = QUERIES[name].format(lake=lake_root.rstrip("/"))
    return duckdb.sql(sql).df()
