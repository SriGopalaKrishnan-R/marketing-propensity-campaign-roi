"""Publication-grade visualizations for Marketing Propensity & Economic Campaign ROI."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

NAVY = "#00175A"
BLUE = "#006FCF"
TEAL = "#00875A"
RED = "#D9381E"
AMBER = "#D97706"
SLATE = "#64748B"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.7)


def plot_eda_macro_and_leakage(
    sql_profile: pd.DataFrame,
    leakage_cmp: pd.DataFrame,
    df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 1: Macro-rate conversion regimes, contact fatigue, and target-leakage audit."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    # Panel A: Conversion Rate by Euribor Regime & Prior Outcome
    ax = axes[0]
    _style_ax(ax)
    piv = sql_profile.pivot(index="rate_regime", columns="prior_outcome", values="conversion_rate_pct").fillna(0.0)
    order = [r for r in ["Low Rate (<2%)", "Mid Rate (2-4.5%)", "High Rate (>=4.5%)"] if r in piv.index]
    piv = piv.reindex(order)
    x = np.arange(len(piv))
    w = 0.25
    for idx, (col, clr) in enumerate([("nonexistent", SLATE), ("failure", AMBER), ("success", TEAL)]):
        if col in piv.columns:
            ax.bar(x + (idx - 1) * w, piv[col], width=w, label=f"Prior: {col}", color=clr)
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index, fontsize=8.5, rotation=8)
    ax.set_ylabel("Conversion Rate (%)", fontsize=10)
    ax.set_title("A. Macro Rate Regime x Prior Engagement", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel B: Contact Fatigue Curve
    ax = axes[1]
    _style_ax(ax)
    fat = (
        df.assign(camp_cap=df["campaign"].clip(upper=8))
        .groupby("camp_cap", as_index=False)["y"]
        .agg(rate="mean", n="count")
    )
    ax.plot(fat["camp_cap"], fat["rate"] * 100.0, marker="o", color=BLUE, linewidth=2.3)
    ax.fill_between(fat["camp_cap"], fat["rate"] * 100.0, alpha=0.12, color=BLUE)
    ax.set_xticks(range(1, 9))
    ax.set_xticklabels([str(i) if i < 8 else "8+" for i in range(1, 9)])
    ax.set_xlabel("Outreach Attempts in Current Campaign", fontsize=10)
    ax.set_ylabel("Conversion Rate (%)", fontsize=10)
    ax.set_title("B. Diminishing Returns from Contact Fatigue", fontsize=11, fontweight="bold", color=NAVY, pad=10)

    # Panel C: Target Leakage Ablation Audit (`duration` trap)
    ax = axes[2]
    _style_ax(ax)
    labels = leakage_cmp["setting"].tolist()
    aucs = leakage_cmp["roc_auc"].tolist()
    lifts = leakage_cmp["top_decile_lift"].tolist()
    bars = ax.bar(labels, aucs, color=[RED, TEAL], width=0.48)
    for bar, a, lft in zip(bars, aucs, lifts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"AUC = {a:.3f}\nLift = {lft:.2f}x",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Holdout ROC-AUC", fontsize=10)
    ax.set_title("C. Leakage Audit: Dropping Post-Call 'duration'", fontsize=11, fontweight="bold", color=NAVY, pad=10)

    fig.suptitle(
        "Prospect Targeting Exploratory Analysis & Leakage Governance (N = 41,188 Bank Campaigns)",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "01_eda_macro_and_leakage_audit.png", bbox_inches="tight")
    plt.close(fig)


def plot_propensity_lift_and_gains(
    results: dict,
    gains_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 2: Holdout ROC/PR comparison, Cumulative Gains chart, and Decile Lift bar chart."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    # Panel A: Model Benchmark (ROC-AUC & Top-Decile Lift)
    ax = axes[0]
    _style_ax(ax)
    names = [k for k in results.keys() if k != "XGBoost (Raw)"]
    aucs = [results[k]["test_metrics"]["roc_auc"] for k in names]
    lifts = [results[k]["test_metrics"]["top_decile_lift"] for k in names]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, aucs, color=[SLATE, AMBER, "#7C3AED", TEAL, NAVY][: len(names)], height=0.58)
    for yp, a, lft in zip(y_pos, aucs, lifts):
        ax.text(a + 0.005, yp, f"{a:.3f} ({lft:.2f}x)", va="center", fontsize=8.5, fontweight="bold", color=NAVY)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlim(0.60, 0.90)
    ax.set_xlabel("Holdout ROC-AUC (with Top-Decile Lift)", fontsize=10)
    ax.set_title("A. Pre-Call Model Benchmark (No Leakage)", fontsize=11, fontweight="bold", color=NAVY, pad=10)

    # Panel B: Cumulative Gains Curve
    ax = axes[1]
    _style_ax(ax)
    x_pts = np.concatenate([[0], gains_df["cum_pop_pct"].to_numpy()])
    y_pts = np.concatenate([[0], gains_df["cum_gains_pct"].to_numpy()])
    ax.plot(x_pts, y_pts, marker="o", color=BLUE, linewidth=2.4, label="XGBoost (Calibrated)")
    ax.plot([0, 100], [0, 100], linestyle=":", color=SLATE, linewidth=1.4, label="Random Targeting")
    top30_gain = float(gains_df.loc[gains_df["decile"].astype(int) == 3, "cum_gains_pct"].iloc[0])
    ax.scatter([30], [top30_gain], color=TEAL, s=65, zorder=5)
    ax.annotate(
        f"Top 30% captures\n{top30_gain:.1f}% of conversions",
        xy=(30, top30_gain),
        xytext=(42, top30_gain - 14),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.2},
        fontsize=8.8,
        fontweight="bold",
        color=TEAL,
    )
    ax.set_xlabel("% of Prospect Base Contacted", fontsize=10)
    ax.set_ylabel("% of Total Conversions Captured", fontsize=10)
    ax.set_title("B. Cumulative Gains Curve", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Panel C: Decile Lift Chart
    ax = axes[2]
    _style_ax(ax)
    dec = gains_df["decile"].astype(int)
    bar_cols = [TEAL if l >= 2.0 else (BLUE if l >= 1.0 else SLATE) for l in gains_df["lift"]]
    bars = ax.bar(dec, gains_df["lift"], color=bar_cols, width=0.62)
    ax.axhline(1.0, color=RED, linestyle="--", linewidth=1.2, label="Random Baseline (1.0x)")
    for bar, lft in zip(bars, gains_df["lift"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, f"{lft:.1f}x", ha="center", fontsize=8, fontweight="bold", color=NAVY)
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, max(gains_df["lift"]) * 1.18)
    ax.set_xlabel("Propensity Decile (1 = Highest Propensity)", fontsize=10)
    ax.set_ylabel("Conversion Lift vs. Population Avg", fontsize=10)
    ax.set_title("C. Decile Lift Separation", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.suptitle(
        "Marketing Propensity Model Performance & Targeting Lift (Out-of-Sample Holdout)",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "02_propensity_lift_and_gains.png", bbox_inches="tight")
    plt.close(fig)


def plot_economic_campaign_roi(
    sweep_df: pd.DataFrame,
    strategy_df: pd.DataFrame,
    heatmap_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 3: Cumulative Net Campaign Profit curve, strategy comparison, and Segment ROI heatmap."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=300)

    # Panel A: Profit Curve vs % Contacted
    ax = axes[0]
    _style_ax(ax)
    ax.plot(sweep_df["pct_base_contacted"], sweep_df["net_campaign_profit_usd"] / 1000.0, color=TEAL, linewidth=2.4)
    opt_idx = sweep_df["net_campaign_profit_usd"].idxmax()
    opt_row = sweep_df.loc[opt_idx]
    ax.axvline(opt_row["pct_base_contacted"], color=NAVY, linestyle="--", linewidth=1.3)
    ax.scatter([opt_row["pct_base_contacted"]], [opt_row["net_campaign_profit_usd"] / 1000.0], color=NAVY, s=60, zorder=5)
    ax.annotate(
        f"Profit Peak @ {opt_row['pct_base_contacted']:.0f}% Contacted\n${opt_row['net_campaign_profit_usd']/1000:.1f}k Net Profit",
        xy=(opt_row["pct_base_contacted"], opt_row["net_campaign_profit_usd"] / 1000.0),
        xytext=(opt_row["pct_base_contacted"] + 12, opt_row["net_campaign_profit_usd"] / 1000.0 * 0.80),
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.2},
        fontsize=8.5,
        fontweight="bold",
        color=NAVY,
    )
    ax.set_xlabel("% of Prospect Base Contacted (Ranked by Propensity)", fontsize=10)
    ax.set_ylabel("Net Campaign Profit ($ Thousands)", fontsize=10)
    ax.set_title("A. Profit Curve & Optimal Outreach Depth", fontsize=11, fontweight="bold", color=NAVY, pad=10)

    # Panel B: Strategy Net Profit & ROI%
    ax = axes[1]
    _style_ax(ax)
    names = strategy_df["strategy"].tolist()
    profits = (strategy_df["net_campaign_profit_usd"] / 1000.0).tolist()
    rois = strategy_df["campaign_roi_pct"].tolist()
    cols = [SLATE, AMBER, BLUE, TEAL]
    bars = ax.bar(names, profits, color=cols[: len(names)], width=0.52)
    for bar, p, r in zip(bars, profits, rois):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(profits) * 0.025,
            f"${p:.1f}k\n(ROI: {r:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_ylim(0, max(profits) * 1.26)
    ax.set_ylabel("Net Campaign Profit ($ Thousands)", fontsize=10)
    ax.set_title("B. Bayesian EV Cutoff Maximizes Profit & ROI", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.tick_params(axis="x", labelsize=8.2, rotation=10)

    # Panel C: Segment Expected Value Heatmap (Age x Macro Rate Regime)
    ax = axes[2]
    data = heatmap_df.to_numpy(dtype=float)
    im = ax.imshow(data, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(np.arange(len(heatmap_df.columns)))
    ax.set_xticklabels(heatmap_df.columns, fontsize=8.5, rotation=10)
    ax.set_yticks(np.arange(len(heatmap_df.index)))
    ax.set_yticklabels(heatmap_df.index, fontsize=9)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"${val:+.1f}", ha="center", va="center", fontsize=9, fontweight="bold", color="#0F172A")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Net EV / Contact ($)", fontsize=9)
    ax.set_title("C. Net EV/Contact ($) by Age x Rate Regime", fontsize=11, fontweight="bold", color=NAVY, pad=10)

    fig.suptitle(
        "Economic Campaign Optimization — Eliminating Unprofitable Outreach (USD 180 Margin vs. USD 12 Cost)",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "03_economic_campaign_roi.png", bbox_inches="tight")
    plt.close(fig)


def plot_shap_targeting_insights(
    imp_df: pd.DataFrame,
    macro_stress_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 4: Exact TreeSHAP targeting drivers + Macro-Regime stress validation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0), dpi=300)

    # Panel A: Top 12 TreeSHAP Drivers
    ax = axes[0]
    _style_ax(ax)
    top12 = imp_df.head(12).iloc[::-1]
    ax.barh(top12["feature"], top12["mean_abs_shap"], color=BLUE, height=0.65)
    ax.set_xlabel("Mean |TreeSHAP Value| (Propensity Log-Odds Impact)", fontsize=10)
    ax.set_title("A. Top 12 Propensity Drivers (Exact TreeSHAP)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.tick_params(axis="y", labelsize=8.5)

    # Panel B: Model Robustness Across Macro Interest-Rate Regimes
    ax = axes[1]
    _style_ax(ax)
    x = np.arange(len(macro_stress_df))
    w = 0.35
    b1 = ax.bar(x - w / 2, macro_stress_df["roc_auc"], width=w, color=BLUE, label="ROC-AUC")
    b2 = ax.bar(x + w / 2, macro_stress_df["top_decile_lift"] / 5.0, width=w, color=TEAL, label="Top-Decile Lift (÷5 scale)")
    for bar, val in zip(b1, macro_stress_df["roc_auc"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{val:.3f}", ha="center", fontsize=8.5, fontweight="bold", color=NAVY)
    for bar, val in zip(b2, macro_stress_df["top_decile_lift"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{val:.2f}x", ha="center", fontsize=8.5, fontweight="bold", color=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(macro_stress_df["regime"], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Metric Value", fontsize=10)
    ax.set_title("B. Model Validation Across Macroeconomic Regimes", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.suptitle(
        "Targeting Explainability & Macroeconomic Regime Stress Validation",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "04_shap_targeting_insights.png", bbox_inches="tight")
    plt.close(fig)
