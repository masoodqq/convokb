-- Example warehouse queries (run with: python -m convokb.cli sql "<query>")

-- 1. Which intents drive the most calls from high-value customers?
SELECT c.intent, count(*) AS calls, round(avg(cu.lifetime_value), 0) AS avg_ltv,
       round(avg(c.customer_sentiment), 2) AS avg_sentiment
FROM fact_call c JOIN dim_customer cu USING (customer_id)
GROUP BY c.intent ORDER BY avg_ltv DESC;

-- 2. Agent leaderboard: resolution rate and sentiment turnaround
SELECT a.name, a.team, count(*) AS calls,
       round(avg(CASE WHEN c.resolved THEN 1.0 ELSE 0 END), 2) AS resolution_rate,
       round(avg(c.sentiment_shift), 2) AS avg_sentiment_turnaround
FROM fact_call c JOIN dim_agent a USING (agent_id)
GROUP BY a.agent_id, a.name, a.team ORDER BY resolution_rate DESC, avg_sentiment_turnaround DESC;

-- 3. Churn risk: customers who called to cancel AND have open coverage tickets
SELECT cu.customer_id, cu.plan_id, cu.tenure_months, count(DISTINCT t.ticket_id) AS open_coverage_tickets
FROM fact_call c
JOIN dim_customer cu USING (customer_id)
JOIN fact_ticket t ON t.customer_id = cu.customer_id AND t.category = 'coverage' AND t.status <> 'closed'
WHERE c.intent = 'cancellation'
GROUP BY cu.customer_id, cu.plan_id, cu.tenure_months;

-- 4. Pipeline observability: ingestion outcomes per source
SELECT source, status, count(*) AS objects FROM ingestion_log GROUP BY source, status ORDER BY source;

-- 5. Knowledge-base coverage
SELECT doc_type, count(*) AS docs, sum(n_chunks) AS chunks, sum(pii_redactions) AS pii_redacted
FROM kb_documents GROUP BY doc_type;
