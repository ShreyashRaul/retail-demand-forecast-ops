USE retail_demand_ops;

-- 1. Top SKUs requiring immediate restock by store
SELECT
    r.snapshot_date,
    s.store_nbr,
    s.city,
    pf.family_name,
    ROUND(r.predicted_sales, 1) AS predicted_sales,
    ROUND(r.reorder_point, 1) AS reorder_point,
    ROUND(r.recommended_order_qty, 0) AS order_qty,
    r.restock_alert
FROM fact_restock_recommendations r
JOIN dim_store s ON r.store_nbr = s.store_nbr
JOIN dim_product_family pf ON r.family_id = pf.family_id
WHERE r.restock_alert = 'REORDER'
ORDER BY r.recommended_order_qty DESC;

-- 2. Rolling 7-day actual sales & forecast bias check per store/family
WITH daily_comp AS (
    SELECT
        r.store_nbr,
        pf.family_name,
        r.snapshot_date,
        r.actual_sales,
        r.predicted_sales,
        (r.predicted_sales - r.actual_sales) AS forecast_error
    FROM fact_restock_recommendations r
    JOIN dim_product_family pf ON r.family_id = pf.family_id
)
SELECT
    store_nbr,
    family_name,
    snapshot_date,
    ROUND(AVG(forecast_error) OVER (
        PARTITION BY store_nbr, family_name
        ORDER BY snapshot_date
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ), 2) AS bias_7d_avg
FROM daily_comp
ORDER BY store_nbr, family_name, snapshot_date;

-- 3. Share of total recommended order volume by store
WITH store_orders AS (
    SELECT
        store_nbr,
        SUM(recommended_order_qty) AS store_qty
    FROM fact_restock_recommendations
    GROUP BY store_nbr
)
SELECT
    store_nbr,
    ROUND(store_qty, 0) AS store_qty,
    ROUND(100.0 * store_qty / NULLIF(SUM(store_qty) OVER (), 0), 2) AS pct_share
FROM store_orders
ORDER BY store_qty DESC;