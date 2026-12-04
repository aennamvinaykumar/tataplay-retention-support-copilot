-- Q1 Revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges AS r
JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id
JOIN plans AS p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

-- Q2 Never recharged
SELECT
    s.subscriber_id,
    s.tenure_months,
    s.plan_id
FROM subscribers AS s
LEFT JOIN (
    SELECT DISTINCT subscriber_id
    FROM recharges
    WHERE status = 'success'
) AS successful_recharges
    ON s.subscriber_id = successful_recharges.subscriber_id
WHERE successful_recharges.subscriber_id IS NULL
ORDER BY s.subscriber_id;

-- Q3 Ranking in a city
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(CASE WHEN r.status = 'success' THEN r.amount_inr ELSE 0 END), 0) AS total_revenue
    FROM subscribers AS s
    LEFT JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_revenue,
    RANK() OVER (PARTITION BY city ORDER BY total_revenue DESC) AS revenue_rank,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_revenue DESC) AS revenue_dense_rank,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_revenue DESC, subscriber_id) AS revenue_row_number
FROM subscriber_totals
ORDER BY city, revenue_rank, subscriber_id;

-- Q4 Running total
SELECT
    subscriber_id,
    recharge_date,
    recharge_id,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
