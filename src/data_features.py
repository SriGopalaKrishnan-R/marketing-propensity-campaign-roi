"""DuckDB SQL prospect profiling, macro-economic & relationship feature engineering (leakage-free)."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd


def run_sql_marketing_profile(csv_path: str) -> pd.DataFrame:
    """Profile conversion rate across macroeconomic Euribor regimes & prior engagement via DuckDB SQL."""
    con = duckdb.connect()
    query = """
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
        ROUND(AVG(campaign), 2) AS avg_contacts
    FROM read_csv_auto(?)
    GROUP BY 1, 2
    ORDER BY rate_regime, conversion_rate_pct DESC
    """
    return con.execute(query, [csv_path]).df()


def engineer_marketing_features(df: pd.DataFrame, include_leaky_duration: bool = False) -> pd.DataFrame:
    """Engineer prospect lifecycle, contact fatigue, and macroeconomic features.

    Strictly removes `duration` (post-call target leakage) unless explicitly requested for ablation.
    """
    out = df.copy()
    if not include_leaky_duration and "duration" in out.columns:
        out = out.drop(columns=["duration"])

    # Relationship & prior campaign engagement
    out["was_prev_contacted"] = (out["pdays"] != 999).astype(np.int8)
    out["pdays_clean"] = np.where(out["pdays"] == 999, -1, out["pdays"])
    out["prior_success_flag"] = (out["poutcome"] == "success").astype(np.int8)
    out["contact_fatigue_ratio"] = out["campaign"] / (out["previous"] + 1.0)
    out["log_campaign"] = np.log1p(out["campaign"])

    # Customer lifecycle & debt proxy
    out["is_senior_60p"] = (out["age"] >= 60).astype(np.int8)
    out["is_youth_u30"] = (out["age"] < 30).astype(np.int8)
    out["has_housing_or_personal_loan"] = (
        (out["housing"] == "yes") | (out["loan"] == "yes")
    ).astype(np.int8)
    out["has_cellular"] = (out["contact"] == "cellular").astype(np.int8)

    # Macroeconomic environment features (Finance/Payments external lens)
    out["is_low_rate_regime"] = (out["euribor3m"] < 2.0).astype(np.int8)
    out["rate_x_conf_interaction"] = out["euribor3m"] * np.abs(out["cons_conf_idx"])
    out["emp_to_rate_spread"] = out["emp_var_rate"] - out["euribor3m"]

    # Seasonal quarter proxy
    q_map = {
        "jan": 1, "feb": 1, "mar": 1,
        "apr": 2, "may": 2, "jun": 2,
        "jul": 3, "aug": 3, "sep": 3,
        "oct": 4, "nov": 4, "dec": 4,
    }
    out["quarter"] = out["month"].map(q_map).fillna(2).astype(int)
    return out
