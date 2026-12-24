CREATE DATABASE IF NOT EXISTS retail_demand_ops;
USE retail_demand_ops;

CREATE TABLE IF NOT EXISTS dim_store (
    store_nbr INT PRIMARY KEY,
    city VARCHAR(64) NOT NULL,
    state VARCHAR(64) NOT NULL,
    store_type VARCHAR(16) NOT NULL,
    cluster_id INT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_product_family (
    family_id INT AUTO_INCREMENT PRIMARY KEY,
    family_name VARCHAR(100) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS dim_calendar (
    date_key DATE PRIMARY KEY,
    day_of_week TINYINT NOT NULL,
    week_of_year SMALLINT NOT NULL,
    month_num TINYINT NOT NULL,
    is_weekend TINYINT NOT NULL,
    is_national_holiday TINYINT NOT NULL DEFAULT 0,
    oil_price DECIMAL(10, 3) NULL
);

CREATE TABLE IF NOT EXISTS fact_daily_demand (
    date_key DATE NOT NULL,
    store_nbr INT NOT NULL,
    family_id INT NOT NULL,
    onpromotion INT NOT NULL DEFAULT 0,
    actual_sales DECIMAL(12, 3) NOT NULL DEFAULT 0,
    is_missing_raw TINYINT NOT NULL DEFAULT 0,
    PRIMARY KEY (date_key, store_nbr, family_id),
    CONSTRAINT fk_demand_date FOREIGN KEY (date_key) REFERENCES dim_calendar(date_key),
    CONSTRAINT fk_demand_store FOREIGN KEY (store_nbr) REFERENCES dim_store(store_nbr),
    CONSTRAINT fk_demand_family FOREIGN KEY (family_id) REFERENCES dim_product_family(family_id)
);

CREATE TABLE IF NOT EXISTS fact_restock_recommendations (
    snapshot_date DATE NOT NULL,
    store_nbr INT NOT NULL,
    family_id INT NOT NULL,
    actual_sales DECIMAL(12, 3) NOT NULL DEFAULT 0,
    predicted_sales DECIMAL(12, 3) NOT NULL DEFAULT 0,
    sigma_daily DECIMAL(12, 3) NOT NULL DEFAULT 0,
    lead_time_demand DECIMAL(12, 3) NOT NULL DEFAULT 0,
    safety_stock DECIMAL(12, 3) NOT NULL DEFAULT 0,
    reorder_point DECIMAL(12, 3) NOT NULL DEFAULT 0,
    recommended_order_qty DECIMAL(12, 3) NOT NULL DEFAULT 0,
    restock_alert VARCHAR(16) NOT NULL,
    PRIMARY KEY (snapshot_date, store_nbr, family_id),
    CONSTRAINT fk_restock_date FOREIGN KEY (snapshot_date) REFERENCES dim_calendar(date_key),
    CONSTRAINT fk_restock_store FOREIGN KEY (store_nbr) REFERENCES dim_store(store_nbr),
    CONSTRAINT fk_restock_family FOREIGN KEY (family_id) REFERENCES dim_product_family(family_id)
);