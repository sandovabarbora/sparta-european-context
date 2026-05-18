"""Phase 4 — render outputs/index.html (Czech) from Phase 2 + 3 parquets.

Two-tier report per brief §9.1:
    Section A: Executive Summary (top, ≤ 90 sec read)
        - Sparta's cluster + 3 nearest neighbours in one sentence
        - Atlas scatter (inline SVG, hero size)
        - 3 bullet structural observations
        - Top 10 Scout matches compact table
    Section B: Methodology & Results (below, ~30 min read)
        - PCA loadings table + variance breakdown
        - Cluster summary (5 clusters × auto-label × members)
        - Sparta neighbours by Euclidean + by cosine
        - Per-profile Scout matches with verification URLs
        - Imputer R² + coefficients (full disclosure)
        - Trajectory (if data present)
        - Data sources + timestamps
        - Mandatory Limitations section in Czech (per §9.4)
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sparta_european_context.config import (
    OUTPUTS_DIR,
    PROCESSED_DIR,
    TEMPLATES_DIR,
    configure_logging,
    ensure_dirs,
)

logger = logging.getLogger(__name__)

# Sparta's display name as it appears in our corpus YAML; used throughout
# the report to keep references consistent.
SPARTA_KEY: str = "Sparta Praha"

# AC Sparta Praha sport palette — matches templates/report.html.j2.
# Committed strategy: Sparta-red is load-bearing, white paper, charcoal text.
BG_CREAM: str = "#ffffff"            # paper white
BG_PAPER: str = "#f5f4f2"            # ≈ oklch(96.5% 0.003 30) — wash
ACCENT_COLOR: str = "#c0202b"        # AC Sparta Praha red
ACCENT_DEEP: str = "#8c171f"         # darker for emphasis
NEUTRAL_TEXT: str = "#1a1a1a"        # near-black ink
MUTED_TEXT: str = "#666666"          # secondary text
GRID_COLOR: str = "#d4d4d4"          # rules
# Cluster palette — sport-modular, charcoal-led with Sparta red as the
# focus channel. No pastels; saturated medium tones that read well on
# white. Sparta still gets ACCENT_COLOR; clusters get desaturated
# institutional tones.
CLUSTER_PALETTE: tuple[str, ...] = (
    "#2c3e50",  # deep navy slate
    "#1a5f44",  # forest
    "#8b4d1a",  # umber
    "#5a2c5a",  # deep plum
    "#a8523a",  # rust
    "#3c7280",  # steel blue
    "#7d6435",  # dark olive
    "#4a4a4a",  # dark grey
)

# Semantic outcome colors — drawn from CLUSTER_PALETTE so we don't add
# new tones to the system. Cool institutional vs warm withered, NOT
# green/red competition coding (which would (a) read as slop reflex and
# (b) dilute ACCENT_COLOR's reserved role as the Sparta focus channel).
OUTCOME_ADVANCED: str = "#2c3e50"     # deep navy slate — institutional, made it
OUTCOME_ELIMINATED: str = "#a8523a"   # rust — warm, withered
TRAJECTORY_OTHER: str = "#4a4a4a"     # dark grey — quiet so Sparta-red arrow stays focal

# Metric → Czech reader-friendly label. Used to translate auto-generated
# cluster labels (high_shots_per90 · high_crosses_per90) into something a
# Czech reader can absorb without grokking variable names.
METRIC_CZ: dict[str, tuple[str, str]] = {
    # key                  (positive_label,         negative_label)
    "xg_per90":            ("vysoké xG",            "nízké xG"),
    "xga_per90":           ("vysoké xGA",           "pevná obrana"),
    "possession_pct":      ("vysoké držení míče",   "nízké držení míče"),
    "shots_per90":         ("vysoký objem střel",   "úsporný útok"),
    "sot_pct":             ("vysoká přesnost",      "nízká přesnost"),
    "cards_per90":         ("vysoká agresivita",    "disciplinovanost"),
    "crosses_per90":       ("křídelní hra",         "střed pole"),
    "press_intensity":     ("vysoký pressing",      "blok / čekání"),
}


def humanize_cluster_label(auto_label: str) -> str:
    """Convert 'high_shots_per90 · low_cards_per90' to readable Czech.

    Falls back to the original string if a metric isn't in the dictionary,
    so adding new metrics doesn't silently break the label.
    """
    if not auto_label:
        return ""
    parts: list[str] = []
    for chunk in auto_label.split(" · "):
        chunk = chunk.strip()
        if chunk.startswith("high_"):
            metric = chunk[5:]
            cz = METRIC_CZ.get(metric, (metric, metric))[0]
        elif chunk.startswith("low_"):
            metric = chunk[4:]
            cz = METRIC_CZ.get(metric, (metric, metric))[1]
        else:
            cz = chunk
        parts.append(cz)
    return " · ".join(parts)


# ---------------------------------------------------------------------------
# Atlas SVG generation
# ---------------------------------------------------------------------------


def render_atlas_svg(
    coords: pd.DataFrame,
    loadings: pd.DataFrame | None,
    focus_team: str = SPARTA_KEY,
    width_in: float = 8.5,
    height_in: float = 8.5,
) -> str:
    """Render the PCA scatter as inline SVG.

    Returns the SVG markup as a string (without XML prolog), ready to drop
    into a template via ``{{ atlas_svg | safe }}``.
    """
    import matplotlib

    matplotlib.use("Agg")  # no GUI backend in headless render
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=100)
    fig.patch.set_facecolor(BG_PAPER)
    ax.set_facecolor(BG_CREAM)

    # Split into corpus (labelled) vs background (small grey dots).
    # The 200+ non-corpus rows from scraped leagues clutter the map; show
    # them as context but don't annotate.
    has_corpus_flag = "display_name" in coords.columns
    if has_corpus_flag:
        background = coords[coords["display_name"].isna()]
        foreground = coords[coords["display_name"].notna()]
        if not background.empty:
            ax.scatter(
                background["pca_x"], background["pca_y"],
                s=10, alpha=0.18, color=MUTED_TEXT, edgecolor="none",
                zorder=1,
            )
    else:
        foreground = coords
        background = coords.iloc[0:0]

    # Foreground (corpus): coloured by cluster, labelled
    cluster_col = "cluster_id" if "cluster_id" in foreground.columns else None
    if cluster_col and foreground[cluster_col].notna().any():
        for cid in sorted(foreground[cluster_col].dropna().unique()):
            sub = foreground[foreground[cluster_col] == cid]
            ax.scatter(
                sub["pca_x"], sub["pca_y"],
                s=52, alpha=0.9, edgecolor=BG_CREAM, linewidth=0.7,
                color=CLUSTER_PALETTE[int(cid) % len(CLUSTER_PALETTE)],
                label=f"Klastr {int(cid)}",
                zorder=3,
            )
    else:
        ax.scatter(
            foreground["pca_x"], foreground["pca_y"],
            s=52, alpha=0.9, edgecolor=BG_CREAM, linewidth=0.7,
            color=MUTED_TEXT, zorder=3,
        )

    # Label only corpus clubs
    for _, row in foreground.iterrows():
        name = row.get("display_name") or row.get("team")
        if not name:
            continue
        is_focus = name == focus_team
        ax.annotate(
            name,
            (row["pca_x"], row["pca_y"]),
            fontsize=8 if not is_focus else 11,
            color=ACCENT_COLOR if is_focus else NEUTRAL_TEXT,
            weight="bold" if is_focus else "normal",
            xytext=(4, 4), textcoords="offset points",
            alpha=0.95 if is_focus else 0.75,
            zorder=4,
        )

    # Sparta highlight ring
    focus_row = coords[coords.get("display_name") == focus_team]
    if not focus_row.empty:
        ax.scatter(
            focus_row["pca_x"], focus_row["pca_y"],
            s=240, facecolors="none", edgecolors=ACCENT_COLOR, linewidths=2.2,
            zorder=5,
        )

    ax.axhline(0, color=GRID_COLOR, linewidth=0.6, alpha=0.7)
    ax.axvline(0, color=GRID_COLOR, linewidth=0.6, alpha=0.7)
    ax.set_xlabel(_axis_label("PC1", loadings, "pc1"), color=MUTED_TEXT, fontsize=9)
    ax.set_ylabel(_axis_label("PC2", loadings, "pc2"), color=MUTED_TEXT, fontsize=9)
    ax.tick_params(colors=MUTED_TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    if cluster_col:
        ax.legend(
            loc="lower left", fontsize=7, frameon=False,
            labelcolor=MUTED_TEXT, ncols=2,
        )

    fig.tight_layout()
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg = buf.getvalue()
    # Strip the XML declaration so it sits cleanly inside HTML
    svg = svg.split("?>", 1)[-1].lstrip()
    return svg


def _axis_label(default: str, loadings: pd.DataFrame | None, pc: str) -> str:
    """Build an axis label like 'PC1 (42% rozptylu)' if variance available."""
    if loadings is None or "__variance__" not in loadings.index or pc not in loadings.columns:
        return default
    var = loadings.loc["__variance__", pc]
    return f"{default} ({var * 100:.0f}% rozptylu)"


def render_discriminator_svg(
    features: pd.DataFrame,
    x_metric: str = "xg_per90",
    y_metric: str = "xga_per90",
    focus_team: str = SPARTA_KEY,
) -> str:
    """Two-metric scatter: x=attack quality, y=defensive permissiveness.

    Points coloured by CL outcome group ("advanced" vs "eliminated").
    Means rendered as crosshairs. Sparta marked with the accent ring.
    Y axis inverted so "better defensively" = top of chart.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "outcome_group" not in features.columns:
        return ""
    cl = features[features["outcome_group"].isin(["advanced", "eliminated"])].copy()
    if cl.empty or x_metric not in cl.columns or y_metric not in cl.columns:
        return ""

    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=100)
    fig.patch.set_facecolor(BG_PAPER)
    ax.set_facecolor(BG_CREAM)

    colors = {"advanced": OUTCOME_ADVANCED, "eliminated": OUTCOME_ELIMINATED}
    for grp in ("advanced", "eliminated"):
        sub = cl[cl["outcome_group"] == grp]
        ax.scatter(
            sub[x_metric], sub[y_metric],
            s=80, alpha=0.75, edgecolor=BG_CREAM, linewidth=0.8,
            color=colors[grp],
            label={"advanced": "Postupující (1.–24.)",
                   "eliminated": "Vypadlí (25.–36.)"}[grp],
        )
        # Group mean as a faint crosshair
        ax.axvline(sub[x_metric].mean(), color=colors[grp], alpha=0.25,
                   linewidth=1.0, linestyle="--")
        ax.axhline(sub[y_metric].mean(), color=colors[grp], alpha=0.25,
                   linewidth=1.0, linestyle="--")

    # Labels for every CL club (small)
    for _, row in cl.iterrows():
        name = row.get("display_name") or row.get("team")
        if not name:
            continue
        is_focus = name == focus_team
        ax.annotate(
            name,
            (row[x_metric], row[y_metric]),
            fontsize=8 if not is_focus else 11,
            color=ACCENT_COLOR if is_focus else NEUTRAL_TEXT,
            weight="bold" if is_focus else "normal",
            xytext=(5, 5), textcoords="offset points",
            alpha=0.95 if is_focus else 0.7,
            zorder=4,
        )

    focus = cl[cl["display_name"] == focus_team]
    if not focus.empty:
        ax.scatter(
            focus[x_metric], focus[y_metric],
            s=260, facecolors="none", edgecolors=ACCENT_COLOR,
            linewidths=2.4, zorder=5,
        )

    ax.set_xlabel("xG / 90  →  silnější útok", color=MUTED_TEXT, fontsize=9)
    ax.set_ylabel("xGA / 90  →  permisivnější obrana", color=MUTED_TEXT, fontsize=9)
    ax.tick_params(colors=MUTED_TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=MUTED_TEXT)
    # Subtle title
    ax.text(
        0.5, 1.02,
        "CL 2024/25 ligová fáze · útok vs obrana",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=9, color=MUTED_TEXT, style="italic",
    )

    fig.tight_layout()
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue().split("?>", 1)[-1].lstrip()


def render_trajectory_svg(
    trajectory: pd.DataFrame,
    focus_team: str = SPARTA_KEY,
    width_in: float = 8.5,
    height_in: float = 6.5,
) -> str:
    """Draw 2024/25 → 2025/26 movement arrows on the Atlas PCA basis.

    One arrow per tracked club. Sparta highlighted in accent; other
    tracked comparators in dust-blue. Start point as small open ring,
    end as filled circle, body as tapered arrow.
    Brief §4.6 emphasis: "directional, not definitive" — partial-season
    caveat sits in the chart subtitle.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    if trajectory.empty:
        return ""

    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=100)
    fig.patch.set_facecolor(BG_PAPER)
    ax.set_facecolor(BG_CREAM)

    for _, row in trajectory.iterrows():
        name = row.get("display_name") or row.get("team")
        is_focus = name == focus_team
        color = ACCENT_COLOR if is_focus else TRAJECTORY_OTHER
        alpha = 1.0 if is_focus else 0.75
        lw = 2.2 if is_focus else 1.4

        arrow = FancyArrowPatch(
            (row["pca_x_start"], row["pca_y_start"]),
            (row["pca_x_end"], row["pca_y_end"]),
            arrowstyle="-|>",
            mutation_scale=14 if is_focus else 10,
            color=color, alpha=alpha, linewidth=lw,
            shrinkA=4, shrinkB=4,
        )
        ax.add_patch(arrow)

        ax.scatter(
            [row["pca_x_start"]], [row["pca_y_start"]],
            s=40, facecolors=BG_CREAM, edgecolors=color,
            linewidths=1.2, alpha=alpha, zorder=3,
        )
        ax.scatter(
            [row["pca_x_end"]], [row["pca_y_end"]],
            s=80 if is_focus else 50, color=color, edgecolors=BG_CREAM,
            linewidths=0.8, alpha=alpha, zorder=4,
        )
        ax.annotate(
            name,
            (row["pca_x_end"], row["pca_y_end"]),
            fontsize=10 if is_focus else 8,
            color=ACCENT_DEEP if is_focus else NEUTRAL_TEXT,
            weight="bold" if is_focus else "normal",
            xytext=(8, 4), textcoords="offset points",
            alpha=0.95 if is_focus else 0.8, zorder=5,
        )

    ax.axhline(0, color=GRID_COLOR, linewidth=0.6, alpha=0.7)
    ax.axvline(0, color=GRID_COLOR, linewidth=0.6, alpha=0.7)
    ax.set_xlabel("PC1 (osa zachovaná z 2024/25 modelu)",
                  color=MUTED_TEXT, fontsize=9)
    ax.set_ylabel("PC2 (osa zachovaná z 2024/25 modelu)",
                  color=MUTED_TEXT, fontsize=9)
    ax.tick_params(colors=MUTED_TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    ax.text(
        0.5, 1.04,
        "Trajektorie 2024/25 → 2025/26 · směrová, ne definitivní",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=9, color=MUTED_TEXT, style="italic",
    )

    fig.tight_layout()
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue().split("?>", 1)[-1].lstrip()


def render_predictor_svg(
    predictions: pd.DataFrame,
    focus_team: str = SPARTA_KEY,
) -> str:
    """Per-club: x = LOO-CV predicted P(advance), y = actual outcome (jittered).

    Bands at top/bottom mark "actual advanced" / "actual eliminated".
    Diagonal-ish ideal would have advancers right (high P) + eliminees
    left (low P). Most-wrong clubs (|residual| > 0.4) are labelled.
    Sparta highlighted regardless of residual.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if predictions.empty:
        return ""

    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=100)
    fig.patch.set_facecolor(BG_PAPER)
    ax.set_facecolor(BG_CREAM)

    for actual, y_base, color, label in [
        (1, 1.0, OUTCOME_ADVANCED, "Postoupili (1.–24.)"),
        (0, 0.0, OUTCOME_ELIMINATED, "Vypadli (25.–36.)"),
    ]:
        sub = predictions[predictions["actual_advanced"] == actual]
        jitter = rng.uniform(-0.06, 0.06, size=len(sub))
        ax.scatter(
            sub["predicted_p_advance_loo"], np.full(len(sub), y_base) + jitter,
            s=80, alpha=0.7, edgecolor=BG_CREAM, linewidth=0.7,
            color=color, label=label,
        )

    # Label model-wrong clubs (|residual| > 0.4)
    for _, row in predictions.iterrows():
        name = row["display_name"]
        is_focus = name == focus_team
        if not (row["model_wrong"] or is_focus):
            continue
        y_base = 1.0 if row["actual_advanced"] else 0.0
        ax.annotate(
            name,
            (row["predicted_p_advance_loo"], y_base),
            fontsize=9 if is_focus else 8,
            color=ACCENT_COLOR if is_focus else NEUTRAL_TEXT,
            weight="bold" if is_focus else "normal",
            xytext=(6, 8 if y_base == 1 else -16), textcoords="offset points",
            alpha=0.95,
        )

    # Sparta marker ring
    sparta_row = predictions[predictions["display_name"] == focus_team]
    if not sparta_row.empty:
        y_base = 1.0 if sparta_row["actual_advanced"].iloc[0] else 0.0
        ax.scatter(
            sparta_row["predicted_p_advance_loo"], [y_base],
            s=260, facecolors="none", edgecolors=ACCENT_COLOR,
            linewidths=2.4, zorder=5,
        )

    # 0.5 decision threshold
    ax.axvline(0.5, color=GRID_COLOR, linewidth=1.0, linestyle="--", alpha=0.7)
    ax.text(0.5, 0.5, "  práh modelu", color=MUTED_TEXT, fontsize=7,
            va="center", ha="left", style="italic")

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.4, 1.4)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["vypadl", "postoupil"], color=MUTED_TEXT, fontsize=9)
    ax.set_xlabel(
        "Modelová pravděpodobnost postupu (LOO-CV)",
        color=MUTED_TEXT, fontsize=9,
    )
    ax.tick_params(colors=MUTED_TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    ax.legend(loc="center right", fontsize=8, frameon=False, labelcolor=MUTED_TEXT)
    ax.text(
        0.5, 1.04,
        "Predikce vs realita · L2-regularized logistic regression, 7 stylových metrik",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=9, color=MUTED_TEXT, style="italic",
    )

    fig.tight_layout()
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue().split("?>", 1)[-1].lstrip()


# ---------------------------------------------------------------------------
# Report context assembly
# ---------------------------------------------------------------------------


def _try_read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _try_read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_context(processed_dir: Path = PROCESSED_DIR) -> dict:
    """Read all Phase 2/3 outputs and shape them into a Jinja-ready dict."""
    coords = _try_read(processed_dir / "atlas_coords.parquet")
    features = _try_read(processed_dir / "atlas_team_features.parquet")
    loadings = _try_read(processed_dir / "atlas_pca_loadings.parquet")
    clusters = _try_read(processed_dir / "atlas_clusters.parquet")
    summary = _try_read(processed_dir / "atlas_cluster_summary.parquet")
    neighbors = _try_read(processed_dir / "atlas_neighbors.parquet")
    trajectory = _try_read(processed_dir / "atlas_trajectory.parquet")
    scout_matches = _try_read(processed_dir / "scout_matches.parquet")
    imputer_metrics = _try_read_json(processed_dir / "atlas_imputer_metrics.json")
    discriminators = _try_read(processed_dir / "cl_discriminators.parquet")
    predictions = _try_read(processed_dir / "cl_predictions.parquet")
    predictor_diag = _try_read_json(processed_dir / "cl_predictor_diagnostics.json")
    rigorous = _try_read_json(processed_dir / "cl_predictor_rigorous.json")

    # Loadings frame coming from parquet has metric as a column, not index;
    # set the index for template lookups.
    if not loadings.empty and "metric" in loadings.columns:
        loadings = loadings.set_index("metric")

    # Sparta-focused slices
    sparta_neighbors_euc, sparta_neighbors_cos = [], []
    if not neighbors.empty:
        sn = neighbors[neighbors["focus_team"] == SPARTA_KEY]
        sparta_neighbors_euc = sn[sn["distance_type"] == "euclidean"].head(5).to_dict("records")
        sparta_neighbors_cos = sn[sn["distance_type"] == "cosine"].head(5).to_dict("records")

    sparta_cluster_id = None
    sparta_cluster_label = None
    sparta_cluster_label_cz = None
    sparta_cluster_peers: list[str] = []
    if not clusters.empty:
        srow = clusters[clusters["display_name"] == SPARTA_KEY]
        if not srow.empty:
            sparta_cluster_id = int(srow["cluster_id"].iloc[0])
            if not summary.empty:
                clrow = summary[summary["cluster_id"] == sparta_cluster_id]
                if not clrow.empty:
                    sparta_cluster_label = clrow["auto_label"].iloc[0]
                    sparta_cluster_label_cz = humanize_cluster_label(sparta_cluster_label)
                    # Cluster peers ≠ Sparta, sorted by display
                    members_str = clrow["members"].iloc[0] or ""
                    sparta_cluster_peers = [
                        m.strip() for m in members_str.split(";")
                        if m.strip() and m.strip() != SPARTA_KEY
                    ]

    # Translate auto-labels in the cluster summary table for the methodology section
    summary_records = []
    if not summary.empty:
        for rec in summary.to_dict("records"):
            rec["auto_label_cz"] = humanize_cluster_label(rec.get("auto_label", ""))
            summary_records.append(rec)

    # Generate the SVG
    atlas_svg = ""
    if not coords.empty:
        # Merge cluster_id into coords for colouring
        if not clusters.empty and "cluster_id" in clusters.columns:
            coords = coords.merge(
                clusters[["team", "league", "season", "cluster_id"]],
                on=["team", "league", "season"], how="left",
            )
        atlas_svg = render_atlas_svg(coords, loadings, focus_team=SPARTA_KEY)

    # Discriminator chart + analysis hook for the exec summary
    discriminator_svg = ""
    top_discriminators: list[dict] = []
    if not discriminators.empty and not features.empty:
        # Annotate features with outcome group for the chart
        from sparta_european_context.outcome_analysis import (
            annotate_features, describe_top_discriminators, load_outcomes,
        )
        positions, cutoff = load_outcomes()
        annotated = annotate_features(features, positions, cutoff)
        discriminator_svg = render_discriminator_svg(annotated)
        top_discriminators = describe_top_discriminators(discriminators, n=3)

    # Predictor chart + headline numbers
    predictor_svg = ""
    sparta_prediction: dict = {}
    model_wrong_clubs: list[dict] = []
    top_counterfactuals: list[dict] = []
    if not predictions.empty:
        predictor_svg = render_predictor_svg(predictions, focus_team=SPARTA_KEY)
        sp = predictions[predictions["display_name"] == SPARTA_KEY]
        if not sp.empty:
            row = sp.iloc[0]
            sparta_prediction = {
                "predicted_p": float(row["predicted_p_advance_loo"]),
                "actual_advanced": bool(row["actual_advanced"]),
                "residual": float(row["residual_p"]),
            }
        # Top 5 model-wrong clubs (highest abs residual)
        model_wrong_clubs = predictions.head(5).to_dict("records")
    if predictor_diag and "sparta_counterfactuals" in predictor_diag:
        cfs = predictor_diag["sparta_counterfactuals"]
        top_counterfactuals = sorted(
            [{"metric": k, **v} for k, v in cfs.items()],
            key=lambda x: -abs(x["delta_p"]),
        )[:5]

    return {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="minutes"),
        "season": "2024/25",
        "sparta_key": SPARTA_KEY,
        "n_clubs": int(coords["display_name"].nunique()) if not coords.empty else 0,
        "n_understat_measured_clubs": int(
            features.loc[features["has_understat"], "display_name"].nunique()
        ) if not features.empty
              and "has_understat" in features.columns
              and "display_name" in features.columns
            else 0,
        # n_imputed_clubs counts distinct clubs (not feature rows). The
        # features parquet has one row per club-season (~6 seasons each for
        # trajectory); using row count made the prose render as
        # "Pro 168 klubů ze 39", which is mathematically impossible.
        "n_imputed_clubs": int(
            features.loc[~features["has_understat"], "display_name"].nunique()
        ) if not features.empty
              and "has_understat" in features.columns
              and "display_name" in features.columns
            else 0,
        "atlas_svg": atlas_svg,
        "sparta_cluster_id": sparta_cluster_id,
        "sparta_cluster_label": sparta_cluster_label,
        "sparta_cluster_label_cz": sparta_cluster_label_cz,
        "sparta_cluster_peers": sparta_cluster_peers,
        "sparta_neighbors_euc": sparta_neighbors_euc,
        "sparta_neighbors_cos": sparta_neighbors_cos,
        "cluster_summary": summary_records,
        "loadings": _loadings_to_template(loadings),
        "imputer_metrics": imputer_metrics,
        "scout_matches": scout_matches.to_dict("records") if not scout_matches.empty else [],
        "scout_profiles": _scout_profile_groups(scout_matches),
        "trajectory": trajectory.to_dict("records") if not trajectory.empty else [],
        "trajectory_svg": render_trajectory_svg(trajectory) if not trajectory.empty else "",
        "accent_color": ACCENT_COLOR,
        "discriminator_svg": discriminator_svg,
        "top_discriminators": top_discriminators,
        "discriminators_full": discriminators.to_dict("records") if not discriminators.empty else [],
        "predictor_svg": predictor_svg,
        "predictor_diag": predictor_diag,
        "sparta_prediction": sparta_prediction,
        "model_wrong_clubs": model_wrong_clubs,
        "top_counterfactuals": top_counterfactuals,
        "rigorous": rigorous,
    }


def _loadings_to_template(loadings: pd.DataFrame) -> dict:
    """Reshape loadings frame to a template-friendly dict."""
    if loadings.empty:
        return {"metrics": [], "variance": {}, "cumulative": {}}
    metric_rows = [
        {"metric": idx, "pc1": float(row["pc1"]), "pc2": float(row["pc2"])}
        for idx, row in loadings.iterrows()
        if not str(idx).startswith("__")
    ]
    variance = (
        {pc: float(loadings.loc["__variance__", pc]) for pc in ("pc1", "pc2")}
        if "__variance__" in loadings.index else {}
    )
    cumulative = (
        {pc: float(loadings.loc["__cumulative__", pc]) for pc in ("pc1", "pc2")}
        if "__cumulative__" in loadings.index else {}
    )
    return {"metrics": metric_rows, "variance": variance, "cumulative": cumulative}


def _scout_profile_groups(matches: pd.DataFrame) -> list[dict]:
    """Group scout_matches by profile_key for per-profile rendering."""
    if matches.empty or "profile_key" not in matches.columns:
        return []
    out = []
    for key, g in matches.groupby("profile_key", sort=False):
        out.append({
            "profile_key": key,
            "profile_name": g["profile_name"].iloc[0] if "profile_name" in g.columns else key,
            "addresses_gap": (
                g["profile_addresses_gap"].iloc[0]
                if "profile_addresses_gap" in g.columns else ""
            ),
            "rationale": (
                g["profile_rationale"].iloc[0]
                if "profile_rationale" in g.columns else ""
            ),
            "candidates": g.sort_values("rank").to_dict("records"),
        })
    return out


# ---------------------------------------------------------------------------
# Template rendering
# ---------------------------------------------------------------------------


def render_html(context: dict, templates_dir: Path = TEMPLATES_DIR) -> str:
    """Render the report HTML from templates/report.html.j2."""
    from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

    env = Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=select_autoescape(["html"]),
        # StrictUndefined catches typos in template keys early — we'd rather
        # error than silently render an empty section.
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )

    # Jinja filters that make number formatting palatable in Czech.
    def cz_num(v, precision: int = 2) -> str:
        if v is None or (isinstance(v, float) and (v != v)):  # NaN
            return "—"
        try:
            return f"{float(v):.{precision}f}".replace(".", ",")
        except (TypeError, ValueError):
            return str(v)

    def cz_pct(v, precision: int = 0) -> str:
        if v is None or (isinstance(v, float) and (v != v)):
            return "—"
        try:
            return f"{float(v) * 100:.{precision}f} %".replace(".", ",")
        except (TypeError, ValueError):
            return str(v)

    def cz_eur(v) -> str:
        if v is None or (isinstance(v, float) and (v != v)):
            return "—"
        try:
            n = int(float(v))
            if n >= 1_000_000:
                return f"{n / 1_000_000:.1f} mil. €".replace(".", ",")
            if n >= 1_000:
                return f"{n / 1_000:.0f} tis. €"
            return f"{n} €"
        except (TypeError, ValueError):
            return str(v)

    env.filters["cz_num"] = cz_num
    env.filters["cz_pct"] = cz_pct
    env.filters["cz_eur"] = cz_eur

    template = env.get_template("report.html.j2")
    return template.render(**context)


def write_report(out_path: Path, context: dict, templates_dir: Path = TEMPLATES_DIR) -> Path:
    """Render + write to disk. Returns the path written."""
    html = render_html(context, templates_dir=templates_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    logger.info("Wrote report (%d bytes) → %s", len(html), out_path)
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=str, default=str(OUTPUTS_DIR / "index.html"),
    )
    parser.add_argument(
        "--templates", type=str, default=str(TEMPLATES_DIR),
    )
    parser.add_argument(
        "--processed", type=str, default=str(PROCESSED_DIR),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()

    context = build_context(Path(args.processed))
    write_report(Path(args.out), context, templates_dir=Path(args.templates))
    return 0


if __name__ == "__main__":
    sys.exit(main())
