WITH customer_features AS (
    SELECT customer,
           CAST(julianday(:cutoff) - julianday(MAX(day)) AS INTEGER) AS recency,
           COUNT(DISTINCT invoice) AS frequency,
           ROUND(SUM(net_sales), 2) AS spending_gbp
    FROM purchases
    WHERE day < :cutoff
    GROUP BY customer
)
SELECT CASE WHEN recency <= 60 AND frequency >= 3 THEN 'Recent repeat'
            WHEN recency <= 60 THEN 'Recent occasional'
            WHEN frequency >= 3 THEN 'Inactive repeat'
            ELSE 'Inactive occasional' END AS segment,
       COUNT(*) AS customers,
       ROUND(AVG(recency), 1) AS mean_recency_days,
       ROUND(AVG(frequency), 1) AS mean_invoices,
       ROUND(SUM(spending_gbp), 2) AS gross_product_sales_gbp
FROM customer_features
GROUP BY segment
ORDER BY segment
