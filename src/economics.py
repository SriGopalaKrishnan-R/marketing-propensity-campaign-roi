"""Economic campaign ROI optimization: EV = p_i * Product_Margin - Contact_Cost."""

from __future__ import annotations

import numpy as np
import pandas as pd


PRODUCT_MARGIN_USD = 180.0   # Net lifetime margin per converted product/deposit account ($)
CONTACT_COST_USD = 12.0      # Direct outbound agent + channel cost per prospect contacted ($)


def evaluate_targeting_mask(y_true: np.ndarray, contact_mask: np.ndarray, label: str) -> dict:
    """Evaluate campaign economics for any boolean targeting selection."""
    n_total = len(y_true)
    n_contacted = int(np.sum(contact_mask))
    conversions = int(np.sum(y_true[contact_mask] == 1))
    total_possible_conv = max(int(np.sum(y_true == 1)), 1)

    gross_margin = conversions * PRODUCT_MARGIN_USD
    outreach_cost = n_contacted * CONTACT_COST_USD
    net_profit = gross_margin - outreach_cost
    roi_pct = 100.0 * net_profit / max(outreach_cost, 1.0)
    conv_rate = 100.0 * conversions / max(n_contacted, 1)

    return {
        "strategy": label,
        "pct_base_contacted": 100.0 * n_contacted / max(n_total, 1),
        "prospects_contacted": n_contacted,
        "conversions_captured": conversions,
        "pct_total_conversions_captured": 100.0 * conversions / total_possible_conv,
        "contacted_conv_rate_pct": conv_rate,
        "outreach_cost_usd": float(outreach_cost),
        "gross_margin_usd": float(gross_margin),
        "net_campaign_profit_usd": float(net_profit),
        "campaign_roi_pct": float(roi_pct),
    }


def sweep_contact_fraction(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """Rank prospects by predicted propensity and evaluate cumulative profit from 5% to 100% contacted."""
    order = np.argsort(y_prob)[::-1]
    y_sorted = y_true[order]
    n = len(y_sorted)
    rows = []
    for pct in range(5, 101, 2):
        k = max(int(round(n * pct / 100.0)), 1)
        mask = np.zeros(n, dtype=bool)
        mask[:k] = True
        res = evaluate_targeting_mask(y_sorted, mask, f"Top {pct}%")
        res["cutoff_min_prob"] = float(y_prob[order[k - 1]])
        rows.append(res)
    return pd.DataFrame(rows)


def compute_segment_roi_heatmap(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> pd.DataFrame:
    """Compute expected net campaign profit per contact across Euribor Regime x Age Lifecycle."""
    tmp = pd.DataFrame({
        "y": y_true,
        "prob": y_prob,
        "rate_regime": np.where(df_test["euribor3m"] < 2.0, "Low Rate (<2%)", np.where(df_test["euribor3m"] < 4.5, "Mid Rate (2-4.5%)", "High Rate (>=4.5%)")),
        "age_band": pd.cut(df_test["age"], bins=[17, 30, 45, 60, 100], labels=["18-30", "31-45", "46-60", "60+"]).astype(str),
    })
    tmp["net_ev_usd"] = tmp["y"] * PRODUCT_MARGIN_USD - CONTACT_COST_USD
    piv = tmp.pivot_table(index="age_band", columns="rate_regime", values="net_ev_usd", aggfunc="mean")
    cols_order = [c for c in ["Low Rate (<2%)", "Mid Rate (2-4.5%)", "High Rate (>=4.5%)"] if c in piv.columns]
    return piv.reindex(index=["18-30", "31-45", "46-60", "60+"], columns=cols_order)
