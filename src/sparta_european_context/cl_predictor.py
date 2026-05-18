"""Phase 2.6 — predictive layer: P(advance from CL LP) = f(style metrics).

Why this exists:
    The discriminator analysis (outcome_analysis.py) is descriptive:
    "advancers and eliminees differ on these metrics". A working analyst
    asks two follow-ups:

      1. If we train a classifier on these metrics, how well does it
         actually predict CL outcome?  (i.e. is the descriptive pattern
         strong enough to be useful, or is it noise of a small N?)
      2. What does the model say about Sparta? And — crucially — where
         does it strongly disagree with reality?

    Where the model says "this club should have advanced" but reality
    says they didn't (or vice versa) is the most informative output:
    those gaps are where internal data should provide the missing
    explanation that public data can't.

Design:
    * L2-regularized logistic regression on the 7 z-scored style metrics
      (drop crosses_per90 to avoid known r=0.87 collinearity with shots).
    * Leave-one-out cross-validation — small N (32 clubs), every held-out
      score is a real out-of-sample prediction.
    * Per-club predicted P(advance), residual against actual outcome.
    * Counterfactual: hold all of Sparta's metrics constant except one,
      set that one to the advancer-group mean, recompute P.

Output:
    data/processed/cl_predictions.parquet
        per CL club: actual, predicted_p, residual, club_disagreement_flag
    data/processed/cl_predictor_diagnostics.json
        AUC, accuracy, brier score, per-feature coefficient + odds ratio
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sparta_european_context.atlas_features import ALL_METRICS
from sparta_european_context.config import (
    PROCESSED_DIR,
    RANDOM_SEED,
    configure_logging,
    ensure_dirs,
    set_seeds,
)
from sparta_european_context.outcome_analysis import annotate_features, load_outcomes
from sparta_european_context.utils import write_parquet

logger = logging.getLogger(__name__)

SPARTA_KEY: str = "Sparta Praha"

# Predictor features. Drop crosses_per90 (r=0.87 with shots_per90 on first
# real run) and deep_completions (already dropped from ALL_METRICS).
PREDICTOR_FEATURES: tuple[str, ...] = tuple(
    m for m in ALL_METRICS if m != "crosses_per90"
)


# ---------------------------------------------------------------------------
# Training data assembly
# ---------------------------------------------------------------------------


def assemble_training_data(
    features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Slice the feature frame to (X, y, club_names) for CL LP clubs only."""
    positions, cutoff = load_outcomes()
    annotated = annotate_features(features, positions, cutoff)
    cl = annotated[annotated["outcome_group"].isin(["advanced", "eliminated"])].copy()

    feat_cols = list(PREDICTOR_FEATURES)
    valid = cl[feat_cols].notna().all(axis=1)
    cl = cl.loc[valid].reset_index(drop=True)

    y = (cl["outcome_group"] == "advanced").astype(int)
    X = cl[feat_cols]
    names = cl["display_name"]
    logger.info(
        "Training set: %d CL clubs (advanced=%d, eliminated=%d), %d features",
        len(cl), int(y.sum()), int((1 - y).sum()), len(feat_cols),
    )
    return X, y, names


# ---------------------------------------------------------------------------
# Model training + LOO CV
# ---------------------------------------------------------------------------


def train_with_loo_cv(
    X: pd.DataFrame, y: pd.Series, C: float = 0.5, seed: int = RANDOM_SEED,
) -> tuple["LogisticRegression", dict]:
    """L2-regularized logistic regression + LOO CV scores.

    Args:
        C: inverse regularization strength. 0.5 = moderately strong L2 —
           appropriate for our small-N (32 clubs, 7 features) regime
           where overfitting is the dominant risk.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
    from sklearn.model_selection import LeaveOneOut
    from sklearn.preprocessing import StandardScaler

    # Standardize X — coefficients then comparable across features
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    loo = LeaveOneOut()
    pred_probs = np.zeros(len(y))
    for train_idx, test_idx in loo.split(Xs):
        fold_model = LogisticRegression(
            C=C, penalty="l2", solver="liblinear", random_state=seed,
        )
        fold_model.fit(Xs[train_idx], y.iloc[train_idx])
        pred_probs[test_idx] = fold_model.predict_proba(Xs[test_idx])[:, 1]

    pred_labels = (pred_probs >= 0.5).astype(int)

    # Final model on all data — used for per-club predictions reported below
    final_model = LogisticRegression(
        C=C, penalty="l2", solver="liblinear", random_state=seed,
    )
    final_model.fit(Xs, y)

    diagnostics = {
        "loo_auc": float(roc_auc_score(y, pred_probs)),
        "loo_accuracy": float(accuracy_score(y, pred_labels)),
        "loo_brier_score": float(brier_score_loss(y, pred_probs)),
        "n_train": int(len(y)),
        "n_advanced": int(y.sum()),
        "n_eliminated": int((1 - y).sum()),
        "regularization_C": float(C),
        "loo_pred_probs": pred_probs.tolist(),
        "coefficients": {
            feat: float(coef)
            for feat, coef in zip(PREDICTOR_FEATURES, final_model.coef_[0], strict=True)
        },
        "intercept": float(final_model.intercept_[0]),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
    logger.info(
        "LOO-CV: AUC=%.3f, accuracy=%.3f, brier=%.3f",
        diagnostics["loo_auc"],
        diagnostics["loo_accuracy"],
        diagnostics["loo_brier_score"],
    )
    return final_model, diagnostics


# ---------------------------------------------------------------------------
# Per-club predictions + counterfactual
# ---------------------------------------------------------------------------


def build_predictions_frame(
    names: pd.Series, y: pd.Series, diagnostics: dict,
) -> pd.DataFrame:
    """Per-club: actual, predicted_p (LOO), residual, disagreement flag."""
    preds = np.array(diagnostics["loo_pred_probs"])
    actual = y.values
    df = pd.DataFrame({
        "display_name": names.values,
        "actual_advanced": actual,
        "predicted_p_advance_loo": preds,
        # Residual: positive = model thought "advance" more than reality
        "residual_p": preds - actual,
        "abs_residual": np.abs(preds - actual),
    })
    # "Disagreement" = model's confident prediction was wrong (|residual| > 0.4)
    df["model_wrong"] = df["abs_residual"] > 0.4
    return df.sort_values("abs_residual", ascending=False).reset_index(drop=True)


def counterfactual(
    X_row: pd.Series,
    diagnostics: dict,
    feature: str,
    new_value: float,
) -> tuple[float, float]:
    """Compute (baseline_p, counterfactual_p) for a single club row.

    Holds all other features at their actual values; changes one feature to
    new_value (in RAW units — same as what's in X_row). Internally
    standardizes using the trained scaler stats and applies the logistic
    coefficients to get a calibrated probability.
    """
    feat_cols = list(PREDICTOR_FEATURES)
    if feature not in feat_cols:
        raise ValueError(f"{feature} not in predictor features {feat_cols}")

    mean = np.array(diagnostics["scaler_mean"])
    scale = np.array(diagnostics["scaler_scale"])
    coefs = np.array([diagnostics["coefficients"][f] for f in feat_cols])
    intercept = diagnostics["intercept"]

    def _p(raw_vec: np.ndarray) -> float:
        z = (raw_vec - mean) / scale
        logit = z @ coefs + intercept
        return float(1.0 / (1.0 + np.exp(-logit)))

    baseline = X_row[feat_cols].values.astype(float)
    counterfactual_vec = baseline.copy()
    counterfactual_vec[feat_cols.index(feature)] = new_value
    return _p(baseline), _p(counterfactual_vec)


def sparta_counterfactuals(
    X: pd.DataFrame, y: pd.Series, names: pd.Series, diagnostics: dict,
) -> dict:
    """For Sparta, what does the model say if we lift each metric to the
    advancer-group mean? Reports per-metric ΔP."""
    sparta_idx = names[names == SPARTA_KEY].index
    if len(sparta_idx) == 0:
        return {}
    i = sparta_idx[0]
    sparta_row = X.iloc[i]

    adv_mask = y == 1
    out = {}
    for feat in PREDICTOR_FEATURES:
        adv_mean = float(X.loc[adv_mask, feat].mean())
        baseline_p, cf_p = counterfactual(sparta_row, diagnostics, feat, adv_mean)
        out[feat] = {
            "sparta_value": float(sparta_row[feat]),
            "advancer_mean": adv_mean,
            "baseline_p": baseline_p,
            "counterfactual_p": cf_p,
            "delta_p": cf_p - baseline_p,
        }
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=str,
        default=str(PROCESSED_DIR / "atlas_team_features.parquet"),
    )
    parser.add_argument(
        "--out-preds", type=str,
        default=str(PROCESSED_DIR / "cl_predictions.parquet"),
    )
    parser.add_argument(
        "--out-diag", type=str,
        default=str(PROCESSED_DIR / "cl_predictor_diagnostics.json"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    features = pd.read_parquet(args.features)
    X, y, names = assemble_training_data(features)
    model, diagnostics = train_with_loo_cv(X, y)

    preds = build_predictions_frame(names, y, diagnostics)
    cfs = sparta_counterfactuals(X, y, names, diagnostics)
    diagnostics["sparta_counterfactuals"] = cfs

    write_parquet(preds, Path(args.out_preds))
    Path(args.out_diag).write_text(
        json.dumps(diagnostics, indent=2, default=float), encoding="utf-8",
    )
    logger.info("Wrote diagnostics → %s", args.out_diag)

    # Stdout report
    print(f"\nLOO-CV  AUC = {diagnostics['loo_auc']:.3f}  ·  "
          f"accuracy = {diagnostics['loo_accuracy']:.3f}  ·  "
          f"brier = {diagnostics['loo_brier_score']:.3f}")
    print(f"n_train = {diagnostics['n_train']} "
          f"(advanced={diagnostics['n_advanced']}, "
          f"eliminated={diagnostics['n_eliminated']})")

    print(f"\nCoefficients (standardized z-space):")
    for f, c in sorted(diagnostics["coefficients"].items(),
                       key=lambda kv: -abs(kv[1])):
        sign = "+" if c >= 0 else ""
        print(f"  {f:24s}  β = {sign}{c:+.2f}  →  odds ratio per +1σ = {np.exp(c):.2f}")

    print(f"\nTop 5 model-vs-reality disagreements:")
    top_wrong = preds.head(5)
    for _, r in top_wrong.iterrows():
        actual_lbl = "advanced" if r["actual_advanced"] else "eliminated"
        print(f"  {r['display_name']:24s}  pred={r['predicted_p_advance_loo']:.2f}  "
              f"actual={actual_lbl:11s}  residual={r['residual_p']:+.2f}")

    sparta_row = preds[preds["display_name"] == SPARTA_KEY]
    if not sparta_row.empty:
        s = sparta_row.iloc[0]
        print(f"\nSparta: pred = {s['predicted_p_advance_loo']:.1%}  ·  "
              f"actual = eliminated  ·  residual = {s['residual_p']:+.2f}")

    if cfs:
        print(f"\nSparta counterfactuals (raise metric to advancer mean):")
        for feat, info in sorted(cfs.items(), key=lambda kv: -abs(kv[1]["delta_p"])):
            print(f"  {feat:24s}  baseline P = {info['baseline_p']:.1%}  →  "
                  f"if metric = {info['advancer_mean']:.2f} (advancer mean): "
                  f"P = {info['counterfactual_p']:.1%}  (ΔP = {info['delta_p']:+.1%})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
