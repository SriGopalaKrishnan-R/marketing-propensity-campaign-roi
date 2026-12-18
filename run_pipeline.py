"""End-to-end execution script for Project 03: Marketing Propensity & Economic Campaign ROI."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_features import engineer_marketing_features, run_sql_marketing_profile
from src.economics import (
    CONTACT_COST_USD,
    PRODUCT_MARGIN_USD,
    compute_segment_roi_heatmap,
    evaluate_targeting_mask,
    sweep_contact_fraction,
)
from src.models import (
    build_gains_and_lift_table,
    compute_exact_treeshap,
    compute_propensity_metrics,
    run_leakage_ablation,
    train_propensity_models,
)
from src.plots import (
    plot_eda_macro_and_leakage,
    plot_economic_campaign_roi,
    plot_propensity_lift_and_gains,
    plot_shap_targeting_insights,
)


def main() -> None:
    proj_dir = Path(__file__).resolve().parent
    local_data = proj_dir / "data" / "bank.csv"
    data_path = local_data if local_data.exists() else proj_dir.parent / "data" / "bank.csv"
    fig_dir = proj_dir / "figures"
    out_dir = proj_dir / "outputs"
    fig_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)

    print("[1/6] Running DuckDB SQL macro-regime profiling & leakage-free feature engineering...")
    sql_profile = run_sql_marketing_profile(str(data_path))
    sql_profile.to_csv(out_dir / "sql_macro_conversion_profile.csv", index=False)

    raw_df = pd.read_csv(data_path)
    target_col = "y"
    train_idx, temp_idx = train_test_split(raw_df.index, test_size=0.35, stratify=raw_df[target_col], random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=20.0 / 35.0, stratify=raw_df.loc[temp_idx, target_col], random_state=42)

    # Leakage ablation: compare with vs without `duration`
    leaky_df = engineer_marketing_features(raw_df, include_leaky_duration=True)
    clean_df = engineer_marketing_features(raw_df, include_leaky_duration=False)

    feat_cols_leaky = [c for c in leaky_df.columns if c != target_col]
    feat_cols_clean = [c for c in clean_df.columns if c != target_col]

    leaky_metrics = run_leakage_ablation(
        leaky_df.loc[train_idx, feat_cols_leaky],
        raw_df.loc[train_idx, target_col].to_numpy(),
        leaky_df.loc[test_idx, feat_cols_leaky],
        raw_df.loc[test_idx, target_col].to_numpy(),
    )

    print("[2/6] Training Logistic Regression, Random Forest, Neural MLP, HistGB & XGBoost (No Leakage)...")
    X_train, y_train = clean_df.loc[train_idx, feat_cols_clean], clean_df.loc[train_idx, target_col].to_numpy()
    X_val, y_val = clean_df.loc[val_idx, feat_cols_clean], clean_df.loc[val_idx, target_col].to_numpy()
    X_test, y_test = clean_df.loc[test_idx, feat_cols_clean], clean_df.loc[test_idx, target_col].to_numpy()

    results, enc_feat_names, X_te_enc = train_propensity_models(X_train, y_train, X_val, y_val, X_test, y_test)
    bench_df = pd.DataFrame([{"model": k, **v["test_metrics"]} for k, v in results.items()])
    bench_df.to_csv(out_dir / "propensity_model_benchmark.csv", index=False)
    print(bench_df[["model", "roc_auc", "pr_auc", "brier", "top_decile_lift"]].to_string(index=False))

    champ_metrics = results["XGBoost (Calibrated)"]["test_metrics"]
    leakage_cmp = pd.DataFrame([
        {"setting": "Leaky (w/ Call Duration)", **leaky_metrics},
        {"setting": "Production (Pre-Call)", **champ_metrics},
    ])
    leakage_cmp.to_csv(out_dir / "leakage_ablation_audit.csv", index=False)

    print("[3/6] Computing Decile Lift, Cumulative Gains & Economic Campaign ROI...")
    cal_test_p = results["XGBoost (Calibrated)"]["test_prob"]
    gains_df = build_gains_and_lift_table(y_test, cal_test_p)
    gains_df.to_csv(out_dir / "decile_lift_and_gains.csv", index=False)

    sweep_df = sweep_contact_fraction(y_test, cal_test_p)
    sweep_df.to_csv(out_dir / "campaign_profit_curve.csv", index=False)

    # Compare 4 targeting strategies on holdout test set
    breakeven_p = CONTACT_COST_USD / PRODUCT_MARGIN_USD  # 12 / 180 = 6.67%
    top20_cutoff = float(np.quantile(cal_test_p, 0.80))
    heuristic_mask = ((X_test["prior_success_flag"] == 1) | (X_test["euribor3m"] < 2.0)).to_numpy()

    strategies = [
        evaluate_targeting_mask(y_test, np.ones(len(y_test), dtype=bool), "Blanket (100%)"),
        evaluate_targeting_mask(y_test, heuristic_mask, "Rule Heuristic"),
        evaluate_targeting_mask(y_test, cal_test_p >= top20_cutoff, "Top-20% Propensity"),
        evaluate_targeting_mask(y_test, cal_test_p >= breakeven_p, "Bayesian EV (p>=6.7%)"),
    ]
    strategy_df = pd.DataFrame(strategies)
    strategy_df.to_csv(out_dir / "campaign_strategy_comparison.csv", index=False)
    print(
        strategy_df[
            [
                "strategy",
                "pct_base_contacted",
                "pct_total_conversions_captured",
                "contacted_conv_rate_pct",
                "net_campaign_profit_usd",
                "campaign_roi_pct",
            ]
        ].to_string(index=False)
    )

    heatmap_df = compute_segment_roi_heatmap(X_test, y_test, cal_test_p)
    heatmap_df.to_csv(out_dir / "segment_ev_heatmap.csv")

    print("[4/6] Computing exact TreeSHAP explanations & Macro-Regime stress tests...")
    imp_df = compute_exact_treeshap(results["XGBoost (Raw)"]["model"], X_te_enc, enc_feat_names)
    imp_df.to_csv(out_dir / "treeshap_propensity_drivers.csv", index=False)

    regime_labels = np.where(
        X_test["euribor3m"] < 2.0,
        "Low Rate (<2%)",
        np.where(X_test["euribor3m"] < 4.5, "Mid Rate (2-4.5%)", "High Rate (>=4.5%)"),
    )
    stress_rows = []
    for reg in ["Low Rate (<2%)", "Mid Rate (2-4.5%)", "High Rate (>=4.5%)"]:
        mask = regime_labels == reg
        if np.sum(mask) > 50 and np.sum(y_test[mask]) > 5:
            m = compute_propensity_metrics(y_test[mask], cal_test_p[mask])
            stress_rows.append({"regime": reg, "n_test": int(np.sum(mask)), "base_conv_pct": 100.0 * float(np.mean(y_test[mask])), **m})
    macro_stress_df = pd.DataFrame(stress_rows)
    macro_stress_df.to_csv(out_dir / "macro_regime_stress_test.csv", index=False)

    print("[5/6] Rendering publication-grade visualizations to figures/...")
    plot_eda_macro_and_leakage(sql_profile, leakage_cmp, clean_df, fig_dir)
    plot_propensity_lift_and_gains(results, gains_df, fig_dir)
    plot_economic_campaign_roi(sweep_df, strategy_df, heatmap_df, fig_dir)
    plot_shap_targeting_insights(imp_df, macro_stress_df, fig_dir)

    summary = {
        "dataset": "bank.csv",
        "total_prospects": int(len(clean_df)),
        "base_conversion_rate": float(clean_df[target_col].mean()),
        "breakeven_probability_cutoff": breakeven_p,
        "top_5_shap_features": imp_df.head(5).to_dict(orient="records"),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print("[6/6] Done! All artifacts and figures generated in:", proj_dir)


if __name__ == "__main__":
    main()
