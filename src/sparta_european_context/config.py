"""Central configuration: paths, logging, seeds, polite-scraping defaults.

Every other module imports from here. No business logic lives in this file.
"""

from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PACKAGE_ROOT: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PACKAGE_ROOT.parent.parent

CONFIG_DIR: Path = PROJECT_ROOT / "config"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CACHE_DIR: Path = DATA_DIR / "cache"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
TEMPLATES_DIR: Path = PROJECT_ROOT / "templates"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# soccerdata caches under ~/soccerdata by default — we don't move it; we just
# expose the path so other modules can reference it for diagnostics.
SOCCERDATA_HOME: Path = Path(os.environ.get("SOCCERDATA_DIR", Path.home() / "soccerdata"))
SOCCERDATA_CONFIG_DIR: Path = SOCCERDATA_HOME / "config"
SOCCERDATA_LEAGUE_DICT: Path = SOCCERDATA_CONFIG_DIR / "league_dict.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

RANDOM_SEED: int = 42


def set_seeds(seed: int = RANDOM_SEED) -> None:
    """Set numpy and stdlib seeds. UMAP/sklearn accept random_state explicitly."""
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Scraping etiquette
# ---------------------------------------------------------------------------

# FBref rate limits aggressively. soccerdata defaults to 3s between calls;
# we keep that as the source of truth and only set a slightly longer floor
# for our direct-BS4 fallback path.
FBREF_SLEEP_SECONDS: float = 3.0
TRANSFERMARKT_SLEEP_SECONDS: float = 2.0
CLUBELO_SLEEP_SECONDS: float = 1.0

USER_AGENT: str = (
    "sparta-european-context/0.1 (+research project; contact: barbora@datasimply.eu)"
)

# ---------------------------------------------------------------------------
# Seasons of interest
# ---------------------------------------------------------------------------

# soccerdata accepts several season formats. We pin the unambiguous
# 4-digit-range form "YYYY-YYYY" because the 4-digit shorthand "2425" breaks
# for single-year-code leagues in soccerdata 1.9.x (it sees 2425 > current
# year and falls into the "historical, prepend 19" branch → "1924").
SEASON_CURRENT: str = "2024-2025"
SEASON_NEXT: str = "2025-2026"
SEASONS_FOR_ATLAS: tuple[str, ...] = (SEASON_CURRENT,)
SEASONS_FOR_TRAJECTORY: tuple[str, ...] = (SEASON_CURRENT, SEASON_NEXT)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_LOG_FORMAT: str = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"

_logging_configured: bool = False


def configure_logging(level: int = logging.INFO, log_file: Path | None = None) -> None:
    """Set up root logging once per process.

    Args:
        level: Root log level. INFO for pipeline progress, DEBUG for per-row
            scraping detail (very noisy).
        log_file: Optional path. If provided, mirrors stdout to a rotating
            file alongside terminal output.
    """
    global _logging_configured
    if _logging_configured:
        return

    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(level)
    # Wipe any handlers that uv / pytest may have attached, so our format wins.
    root.handlers.clear()

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    stream = logging.StreamHandler(stream=sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    # Quiet noisy dependencies.
    for noisy in ("urllib3", "soccerdata.utils", "matplotlib.font_manager"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _logging_configured = True


def ensure_dirs() -> None:
    """Create on-disk scaffolding directories if missing. Idempotent."""
    for d in (RAW_DIR, PROCESSED_DIR, CACHE_DIR, OUTPUTS_DIR, FIGURES_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
