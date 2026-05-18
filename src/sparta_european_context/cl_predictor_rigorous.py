"""Phase 2.7 — econometric layer on top of cl_predictor.

What this adds beyond cl_predictor.py:

  1. **Bootstrap confidence intervals on AUC** (B=5000 resamples of
     (X, y) with replacement; LOO-CV inside each bootstrap). Gives a
     non-parametric 95% CI around the headline AUC number.

  2. **Permutation test on AUC** (B=5000 shuffles of y under H0 of
     no signal; LOO-CV inside each permutation). Yields an empirical
     two-sided p-value: "is the observed AUC distinguishable from
     what we'd see if style metrics carried zero information?"

  3. **Multi-specification model**: three nested logistic regressions
     run on the same 31 clubs:
       Spec A: style only (current cl_predictor)
       Spec B: style + league_tier fixed effects (Big-5 / mid / small)
       Spec C: league_tier only (no style)
     Comparison: if style coefficients in B shrink toward zero vs A,
     the style signal was largely a proxy for resources / league
     quality, not a tactical-content signal.

  4. **Calibration**: Hosmer-Lemeshow-style binned plot.

Output:
  data/processed/cl_predictor_rigorous.json
    all spec coefficients, bootstrap CIs, permutation p, calibration bins

Why this matters for the report:
  Without these, "AUC = 0.49" reads as a precise estimate. It is not.
  Without permutation, "barely random" could plausibly mean "useless" or
  "underpowered by 31 obs". Without league FE, the model's coefficients
  could be conflating tactical style with resource base. The rigorous
  layer turns each of these into a testable claim.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sparta_european_context.cl_predictor import (
    PREDICTOR_FEATURES,
    assemble_training_data,
)
from sparta_european_context.config import (
    PROCESSED_DIR,
    RANDOM_SEED,
    configure_logging,
    ensure_dirs,
    set_seeds,
)

logger = logging.getLogger(__name__)

N_BOOTSTRAP: int = 5000
N_PERMUTATION: int = 5000

# League → tier mapping. Big-5 are obvious. "Mid" = Portuguese + Dutch
# (consistent Europa-League / CL playoff regulars). "Small" = everyone
# else, including Czech, Croatian, Belgian, Scottish, Swiss, Ukrainian,
# Serbian etc. — domestic leagues where the typical CL participant is
# the dominant club rather than a tier among many.
LEAGUE_TIER: dict[str, str] = {
    "ENG-Premier League": "big5",
    "ESP-La Liga": "big5",
    "ITA-Serie A": "big5",
    "GER-Bundesliga": "big5",
    "FRA-Ligue 1": "big5",
    "POR-Liga Portugal": "mid",
    "NED-Eredivisie": "mid",
    # everything else → "small"
}


def _tier_of(league: str) -> str:
    return LEAGUE_TIER.get(league, "small")


# ---------------------------------------------------------------------------
# Helpers: AUC, fit-and-predict, single-spec evaluation
# ---------------------------------------------------------------------------


def _auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Wilcoxon-Mann-Whitney AUC. Returns NaN if y_true is degenerate."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # WMW = #pairs where pos > neg + 0.5 × ties, normalized
    wins = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    total = len(pos) * len(neg)
    return float((wins + 0.5 * ties) / total)


def _loo_predict(
    X: np.ndarray, y: np.ndarray, C: float, seed: int,
) -> np.ndarray:
    """LOO-CV out-of-sample predicted probabilities."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    n = len(y)
    out = np.zeros(n)
    for i in range(n):
        train_mask = np.ones(n, dtype=bool)
        train_mask[i] = False
        scaler = StandardScaler().fit(X[train_mask])
        Xs_train = scaler.transform(X[train_mask])
        Xs_test = scaler.transform(X[i: i + 1])
        m = LogisticRegression(C=C, penalty="l2", solver="liblinear", random_state=seed)
        m.fit(Xs_train, y[train_mask])
        out[i] = m.predict_proba(Xs_test)[0, 1]
    return out


def _design_matrix(
    X_style: pd.DataFrame,
    leagues: pd.Series | None = None,
    include_style: bool = True,
    include_tier: bool = False,
) -> np.ndarray:
    """Build a design matrix per spec.

    style only → X
    style + tier → X + 2 tier dummies (big5 + mid; reference = small)
    tier only → 2 tier dummies only
    """
    parts = []
    if include_style:
        parts.append(X_style.values)
    if include_tier:
        if leagues is None:
            raise ValueError("leagues required when include_tier=True")
        tier = leagues.map(_tier_of)
        big5 = (tier == "big5").astype(float).values.reshape(-1, 1)
        mid = (tier == "mid").astype(float).values.reshape(-1, 1)
        parts.append(big5)
        parts.append(mid)
    if not parts:
        raise ValueError("Empty design matrix")
    return np.hstack(parts) if len(parts) > 1 else parts[0]


# ---------------------------------------------------------------------------
# Bootstrap + permutation
# ---------------------------------------------------------------------------


def bootstrap_auc_ci(
    X: np.ndarray, y: np.ndarray,
    n_boot: int = N_BOOTSTRAP, C: float = 0.5, seed: int = RANDOM_SEED,
) -> tuple[float, tuple[float, float], np.ndarray]:
    """Bootstrap CI on LOO-AUC. Returns (point, (lo, hi), full distribution)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    point_preds = _loo_predict(X, y, C=C, seed=seed)
    point_auc = _auc(y, point_preds)

    boot_aucs = np.full(n_boot, np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        # Skip degenerate resamples (one-class)
        if len(np.unique(y[idx])) < 2:
            continue
        try:
            preds_b = _loo_predict(X[idx], y[idx], C=C, seed=seed + b)
            boot_aucs[b] = _auc(y[idx], preds_b)
        except Exception:  # noqa: BLE001
            continue

    valid = boot_aucs[~np.isnan(boot_aucs)]
    lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) > 100 else (np.nan, np.nan)
    logger.info(
        "Bootstrap AUC: point=%.3f, 95%% CI=[%.3f, %.3f] (n_valid=%d/%d)",
        point_auc, lo, hi, len(valid), n_boot,
    )
    return point_auc, (float(lo), float(hi)), valid


def permutation_p(
    X: np.ndarray, y: np.ndarray,
    n_perm: int = N_PERMUTATION, C: float = 0.5, seed: int = RANDOM_SEED,
) -> tuple[float, np.ndarray]:
    """Permutation p-value for observed LOO-AUC vs null distribution."""
    rng = np.random.default_rng(seed + 999)
    obs_preds = _loo_predict(X, y, C=C, seed=seed)
    obs_auc = _auc(y, obs_preds)

    null_aucs = np.full(n_perm, np.nan)
    for p in range(n_perm):
        y_shuf = rng.permutation(y)
        try:
            null_preds = _loo_predict(X, y_shuf, C=C, seed=seed + p + 1)
            null_aucs[p] = _auc(y_shuf, null_preds)
        except Exception:  # noqa: BLE001
            continue

    valid = null_aucs[~np.isnan(null_aucs)]
    # Two-sided: how often does |null AUC - 0.5| ≥ |observed - 0.5|?
    p_val = float(((np.abs(valid - 0.5) >= abs(obs_auc - 0.5)).sum() + 1)
                  / (len(valid) + 1))
    logger.info(
        "Permutation: observed AUC=%.3f, null median=%.3f, p=%.3f (B=%d)",
        obs_auc, np.median(valid), p_val, len(valid),
    )
    return p_val, valid


# ---------------------------------------------------------------------------
# Multi-spec evaluation
# ---------------------------------------------------------------------------


def fit_spec(
    X: np.ndarray, y: np.ndarray, feature_names: list[str],
    spec_label: str, C: float = 0.5, seed: int = RANDOM_SEED,
) -> dict:
    """Fit + LOO-CV evaluate a single spec. Returns coefs + AUC + Brier."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    final = LogisticRegression(
        C=C, penalty="l2", solver="liblinear", random_state=seed,
    )
    final.fit(Xs, y)
    loo_preds = _loo_predict(X, y, C=C, seed=seed)
    return {
        "spec": spec_label,
        "feature_names": feature_names,
        "n": int(len(y)),
        "n_features": int(X.shape[1]),
        "coefficients": dict(zip(feature_names, final.coef_[0], strict=True)),
        "intercept": float(final.intercept_[0]),
        "loo_auc": _auc(y, loo_preds),
        "loo_brier": float(brier_score_loss(y, loo_preds)),
        "loo_pred_probs": loo_preds.tolist(),
    }


# ---------------------------------------------------------------------------
# Calibration bins
# ---------------------------------------------------------------------------


def calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 4,
) -> list[dict]:
    """Bin predictions by quantile and report observed advance rate per bin.

    With n=31, quartiles (4 bins of ~8 each) is the most binning the
    sample supports. Anything finer overfits the bin definitions.
    """
    df = pd.DataFrame({"y": y_true, "p": y_prob})
    df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    out = []
    for b, g in df.groupby("bin", observed=True):
        out.append({
            "bin_range": str(b),
            "n": int(len(g)),
            "predicted_p_mean": float(g["p"].mean()),
            "actual_advance_rate": float(g["y"].mean()),
        })
    return out


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def run_rigorous(features: pd.DataFrame, seed: int = RANDOM_SEED) -> dict:
    """Execute all three rigorous layers + write a structured diagnostics dict."""
    X_style_df, y, names = assemble_training_data(features)
    # We need leagues for tier control; re-merge from annotated frame.
    from sparta_european_context.outcome_analysis import annotate_features, load_outcomes
    positions, cutoff = load_outcomes()
    annotated = annotate_features(features, positions, cutoff)
    cl = annotated[annotated["outcome_group"].isin(["advanced", "eliminated"])].copy()
    feat_cols = list(PREDICTOR_FEATURES)
    valid = cl[feat_cols].notna().all(axis=1)
    cl = cl.loc[valid].reset_index(drop=True)

    X_style = cl[feat_cols]
    leagues = cl["league"]

    # === Multi-spec ===
    style_only_X = _design_matrix(X_style, include_style=True, include_tier=False)
    spec_A = fit_spec(
        style_only_X, y.values, list(PREDICTOR_FEATURES),
        spec_label="A: style only", seed=seed,
    )

    style_tier_X = _design_matrix(X_style, leagues, include_style=True, include_tier=True)
    spec_B = fit_spec(
        style_tier_X, y.values, list(PREDICTOR_FEATURES) + ["tier_big5", "tier_mid"],
        spec_label="B: style + league_tier", seed=seed,
    )

    tier_only_X = _design_matrix(X_style, leagues, include_style=False, include_tier=True)
    spec_C = fit_spec(
        tier_only_X, y.values, ["tier_big5", "tier_mid"],
        spec_label="C: league_tier only", seed=seed,
    )

    # === Bootstrap + permutation on Spec A (the spec we already reported) ===
    point_auc, (lo, hi), boot_dist = bootstrap_auc_ci(
        style_only_X, y.values, seed=seed,
    )
    perm_p, null_dist = permutation_p(style_only_X, y.values, seed=seed)

    # === Calibration on Spec A ===
    calib = calibration_bins(y.values, np.array(spec_A["loo_pred_probs"]))

    # === Sparta tracking across specs ===
    sparta_idx = names[names == "Sparta Praha"].index
    sparta_track = {}
    if len(sparta_idx) > 0:
        i = int(sparta_idx[0])
        sparta_track = {
            "spec_A": spec_A["loo_pred_probs"][i],
            "spec_B": spec_B["loo_pred_probs"][i],
            "spec_C": spec_C["loo_pred_probs"][i],
        }

    diagnostics = {
        "spec_A": spec_A,
        "spec_B": spec_B,
        "spec_C": spec_C,
        "bootstrap": {
            "point_auc": point_auc,
            "ci_95_lower": lo,
            "ci_95_upper": hi,
            "n_valid_resamples": int((~np.isnan(boot_dist)).sum()),
            "n_boot_requested": N_BOOTSTRAP,
        },
        "permutation": {
            "observed_auc": point_auc,
            "null_median_auc": float(np.median(null_dist)),
            "null_p25_auc": float(np.percentile(null_dist, 25)),
            "null_p75_auc": float(np.percentile(null_dist, 75)),
            "p_value_two_sided": perm_p,
            "n_perm": int(len(null_dist)),
        },
        "calibration_bins": calib,
        "sparta_across_specs": sparta_track,
    }
    return diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=str,
        default=str(PROCESSED_DIR / "atlas_team_features.parquet"),
    )
    parser.add_argument(
        "--out", type=str,
        default=str(PROCESSED_DIR / "cl_predictor_rigorous.json"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    features = pd.read_parquet(args.features)
    diag = run_rigorous(features)
    Path(args.out).write_text(
        json.dumps(diag, indent=2, default=float), encoding="utf-8",
    )
    logger.info("Wrote rigorous diagnostics → %s", args.out)

    # Stdout summary — the headline numbers
    print(f"\n=== Multi-specification logistic regression (LOO-CV) ===")
    print(f"{'Spec':30s}  {'AUC':>6s}  {'Brier':>7s}  {'n_feat':>7s}")
    for spec in (diag["spec_A"], diag["spec_B"], diag["spec_C"]):
        print(f"{spec['spec']:30s}  "
              f"{spec['loo_auc']:>6.3f}  "
              f"{spec['loo_brier']:>7.3f}  "
              f"{spec['n_features']:>7d}")

    bs = diag["bootstrap"]
    print(f"\n=== Bootstrap 95% CI on Spec A AUC ===")
    print(f"  Point estimate: {bs['point_auc']:.3f}")
    print(f"  95% CI:         [{bs['ci_95_lower']:.3f}, {bs['ci_95_upper']:.3f}]")
    print(f"  Valid resamples: {bs['n_valid_resamples']}/{bs['n_boot_requested']}")

    pm = diag["permutation"]
    print(f"\n=== Permutation test (H0: AUC = 0.5) ===")
    print(f"  Observed AUC:   {pm['observed_auc']:.3f}")
    print(f"  Null median:    {pm['null_median_auc']:.3f}  "
          f"[IQR: {pm['null_p25_auc']:.3f}, {pm['null_p75_auc']:.3f}]")
    print(f"  Two-sided p:    {pm['p_value_two_sided']:.3f}")
    if pm["p_value_two_sided"] > 0.05:
        print(f"  → AUC is NOT statistically distinguishable from random at α=0.05")
    else:
        print(f"  → AUC IS statistically distinguishable from random at α=0.05")

    print(f"\n=== Spec coefficient stability (style metrics across specs) ===")
    style_only_coefs = diag["spec_A"]["coefficients"]
    style_tier_coefs = {
        k: v for k, v in diag["spec_B"]["coefficients"].items()
        if k in style_only_coefs
    }
    print(f"{'Metric':24s}  {'Spec A':>9s}  {'Spec B':>9s}  {'Δβ':>9s}")
    for k in PREDICTOR_FEATURES:
        a = style_only_coefs[k]
        b = style_tier_coefs[k]
        print(f"  {k:22s}  {a:+9.3f}  {b:+9.3f}  {b - a:+9.3f}")

    print(f"\n=== Calibration (Spec A, LOO predictions) ===")
    print(f"{'Bin':24s}  {'n':>3s}  {'Pred ⌀':>8s}  {'Actual':>8s}")
    for b in diag["calibration_bins"]:
        print(f"  {b['bin_range']:22s}  {b['n']:>3d}  "
              f"{b['predicted_p_mean']:>8.2f}  {b['actual_advance_rate']:>8.2f}")

    if diag["sparta_across_specs"]:
        s = diag["sparta_across_specs"]
        print(f"\n=== Sparta predicted P(advance) across specs ===")
        print(f"  Spec A (style only):           {s['spec_A']:.1%}")
        print(f"  Spec B (style + league tier):  {s['spec_B']:.1%}")
        print(f"  Spec C (tier only):            {s['spec_C']:.1%}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
