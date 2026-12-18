-- HiveQL Prospect Targeting and Macroeconomic Regime Aggregation
-- Database: cfr_marketing_db

CREATE DATABASE IF NOT EXISTS cfr_marketing_db;
USE cfr_marketing_db;

SELECT
    CASE
        WHEN euribor3m < 2.0 THEN 'Low Rate (<2%)'
        WHEN euribor3m < 4.5 THEN 'Mid Rate (2-4.5%)'
        ELSE 'High Rate (>=4.5%)'
    END AS rate_regime,
    poutcome AS prior_outcome,
    COUNT(*) AS prospects,
    SUM(y) AS conversions,
    ROUND(100.0 * AVG(y), 2) AS conversion_rate_pct,
    ROUND(SUM(y * 180.0 - 12.0), 2) AS realized_net_margin_usd
FROM marketing_campaigns_raw
GROUP BY 1, 2
ORDER BY rate_regime, conversion_rate_pct DESC;
