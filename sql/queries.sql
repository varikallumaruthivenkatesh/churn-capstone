SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_revenue,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN (
    SELECT DISTINCT subscriber_id, recharge_id
    FROM recharges
    WHERE status = 'success'
) r
ON s.subscriber_id = r.subscriber_id
WHERE r.recharge_id IS NULL;

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked AS (
    SELECT
        subscriber_id,
        city,
        total_amount,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total_amount DESC
        ) AS rank_num,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total_amount DESC
        ) AS dense_rank_num,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_amount DESC, subscriber_id
        ) AS row_num
    FROM subscriber_totals
)
SELECT
    subscriber_id,
    city,
    total_amount,
    rank_num,
    dense_rank_num,
    row_num,
    SUM(CASE WHEN rank_num = 1 THEN 1 ELSE 0 END)
        OVER (PARTITION BY city) AS rank_one_count
FROM ranked
ORDER BY city, row_num;


SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
AND status = 'success'
ORDER BY recharge_date, recharge_id;
