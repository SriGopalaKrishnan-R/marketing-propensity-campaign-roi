"""Propensity modeling, leakage ablation, Decile Lift, and TreeSHAP explanation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create column transformer for categorical one-hot encoding and numeric standardization."""
    cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def compute_top_decile_lift(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute conversion lift in top 10% scored prospects vs. overall population conversion rate."""
    base_rate = max(float(np.mean(y_true)), 1e-9)
    n_top = max(int(0.10 * len(y_true)), 1)
    top_idx = np.argsort(y_prob)[-n_top:]
    return float(np.mean(y_true[top_idx]) / base_rate)


def compute_propensity_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute discrimination, calibration, and top-decile lift metrics."""
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "top_decile_lift": compute_top_decile_lift(y_true, y_prob),
    }


def train_propensity_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[dict, list[str], np.ndarray]:
    """Train Logistic Regression, Random Forest, Neural MLP, HistGB, and XGBoost (Platt-calibrated)."""
    prep = build_preprocessor(X_train)
    X_tr_enc = prep.fit_transform(X_train)
    X_va_enc = prep.transform(X_val)
    X_te_enc = prep.transform(X_test)
    feat_names = [f.split("__", 1)[-1] for f in prep.get_feature_names_out()]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=0.5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=42
        ),
        "Neural Network (MLP)": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=1e-2,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=50,
            early_stopping=True,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.04, max_depth=5, min_samples_leaf=40, l2_regularization=2.0, random_state=42
        ),
        "XGBoost (Raw)": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.80,
            min_child_weight=20,
            reg_lambda=5.0,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = {}
    for name, clf in models.items():
        if "XGBoost" in name:
            clf.fit(X_tr_enc, y_train, eval_set=[(X_va_enc, y_val)], verbose=False)
        else:
            clf.fit(X_tr_enc, y_train)
        val_p = clf.predict_proba(X_va_enc)[:, 1]
        test_p = clf.predict_proba(X_te_enc)[:, 1]
        results[name] = {
            "model": clf,
            "val_prob": val_p,
            "test_prob": test_p,
            "val_metrics": compute_propensity_metrics(y_val, val_p),
            "test_metrics": compute_propensity_metrics(y_test, test_p),
        }

    # Platt calibration on validation logits for economic expected-value targeting
    raw_champ = results["XGBoost (Raw)"]
    val_logits = logit(np.clip(raw_champ["val_prob"], 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    test_logits = logit(np.clip(raw_champ["test_prob"], 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    platt = LogisticRegression(C=10.0, solver="lbfgs")
    platt.fit(val_logits, y_val)
    cal_val_p = platt.predict_proba(val_logits)[:, 1]
    cal_test_p = platt.predict_proba(test_logits)[:, 1]
    results["XGBoost (Calibrated)"] = {
        "model": raw_champ["model"],
        "calibrator": platt,
        "val_prob": cal_val_p,
        "test_prob": cal_test_p,
        "val_metrics": compute_propensity_metrics(y_val, cal_val_p),
        "test_metrics": compute_propensity_metrics(y_test, cal_test_p),
    }
    return results, feat_names, X_te_enc


def run_leakage_ablation(
    X_train_leaky: pd.DataFrame,
    y_train: np.ndarray,
    X_test_leaky: pd.DataFrame,
    y_test: np.ndarray,
) -> dict:
    """Quantify the artificial AUC inflation caused by post-call `duration` leakage."""
    prep = build_preprocessor(X_train_leaky)
    X_tr = prep.fit_transform(X_train_leaky)
    X_te = prep.transform(X_test_leaky)
    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, tree_method="hist", n_jobs=-1, random_state=42
    )
    clf.fit(X_tr, y_train, verbose=False)
    p = clf.predict_proba(X_te)[:, 1]
    return compute_propensity_metrics(y_test, p)


def build_gains_and_lift_table(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """Compute decile lift and cumulative gains table (Decile 1 = highest propensity)."""
    tmp = pd.DataFrame({"y": y_true, "prob": y_prob})
    tmp["decile"] = pd.qcut(tmp["prob"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    agg = (
        tmp.groupby("decile", observed=False)
        .agg(
            prospects=("y", "count"),
            conversions=("y", "sum"),
            avg_pred_prob=("prob", "mean"),
            obs_conv_rate=("y", "mean"),
        )
        .reset_index()
    )
    base_rate = max(float(np.mean(y_true)), 1e-9)
    total_conv = max(int(agg["conversions"].sum()), 1)
    agg["lift"] = agg["obs_conv_rate"] / base_rate
    agg["cum_gains_pct"] = 100.0 * agg["conversions"].cumsum() / total_conv
    agg["cum_pop_pct"] = 10.0 * agg["decile"].astype(int)
    return agg


def compute_exact_treeshap(
    xgb_model: xgb.XGBClassifier,
    X_enc: np.ndarray,
    feat_names: list[str],
) -> pd.DataFrame:
    """Compute exact TreeSHAP feature importance via XGBoost native pred_contribs."""
    contribs = xgb_model.get_booster().predict(xgb.DMatrix(X_enc), pred_contribs=True)
    shap_vals = contribs[:, :-1]
    return (
        pd.DataFrame({"feature": feat_names, "mean_abs_shap": np.mean(np.abs(shap_vals), axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
