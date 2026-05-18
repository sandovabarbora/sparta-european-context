"""Shared utilities: name normalization, polite-scraping helpers, IO wrappers.

Kept dependency-light so smoke tests can import without heavy ML packages.
"""

from __future__ import annotations

import logging
import time
import unicodedata
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Name normalization
# ---------------------------------------------------------------------------
# Club and player names diverge across FBref, Transfermarkt, and ClubElo
# (accents, suffixes like "CF" / "FC", romanization). We normalize once,
# match on the normalized form, then keep the source-of-truth display name.

_CLUB_SUFFIXES = (
    " fc", " cf", " sc", " ac", " bk", " sk", " fk", " af",
    " ud", " cd", " ca", " club", " 1893", " 1900", " 1901",
)


def normalize_name(name: str) -> str:
    """Return a stripped, lowercased, accent-free form for fuzzy matching.

    Example:
        >>> normalize_name("Sparta Praha")
        'sparta praha'
        >>> normalize_name("Bayer 04 Leverkusen")
        'bayer 04 leverkusen'
        >>> normalize_name("Atlético Madrid")
        'atletico madrid'
    """
    if not name:
        return ""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii")
    return " ".join(ascii_only.lower().split())


def normalize_club(name: str) -> str:
    """Aggressive club-name normalization, including trailing-suffix removal.

    Useful for cross-source club matching where FBref carries "Manchester Utd"
    and Transfermarkt carries "Manchester United FC". Always keep both the
    raw and normalized form in your dataframe so the display layer is honest.
    """
    n = normalize_name(name)
    for suffix in _CLUB_SUFFIXES:
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    return n.strip()


# ---------------------------------------------------------------------------
# Polite scraping
# ---------------------------------------------------------------------------


def polite_sleep(seconds: float, jitter_frac: float = 0.1) -> None:
    """Sleep ``seconds`` plus uniform jitter to avoid synchronized request bursts.

    Args:
        seconds: Base sleep interval.
        jitter_frac: Fraction of ``seconds`` to add as random jitter (0.1 = ±10%).
    """
    import random as _random  # local import keeps utils importable without seeding

    if seconds <= 0:
        return
    jitter = seconds * jitter_frac * (2 * _random.random() - 1)
    time.sleep(max(0.0, seconds + jitter))


def iter_with_progress(
    items: Iterable[T],
    *,
    desc: str = "",
    total: int | None = None,
) -> Iterable[T]:
    """Wrap iter with tqdm when available, plain pass-through otherwise."""
    try:
        from tqdm import tqdm

        return tqdm(items, desc=desc, total=total)
    except ImportError:
        return items


# ---------------------------------------------------------------------------
# Parquet IO with directory creation
# ---------------------------------------------------------------------------


def write_parquet(df: Any, path: Path, *, index: bool = False) -> Path:
    """Write a DataFrame to parquet, ensuring the parent directory exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=index)
    logger.info("Wrote %d rows × %d cols → %s", len(df), len(df.columns), path)
    return path


def read_parquet_or_empty(path: Path) -> Any:
    """Return parquet at ``path``, or an empty DataFrame if absent."""
    import pandas as pd

    if not path.exists():
        logger.warning("Parquet not found at %s — returning empty frame", path)
        return pd.DataFrame()
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Safe iteration over scraping targets
# ---------------------------------------------------------------------------


def with_retry_logging(
    fn: Callable[..., T],
    *args: Any,
    label: str = "<call>",
    **kwargs: Any,
) -> T | None:
    """Invoke ``fn`` and log+swallow exceptions, returning None on failure.

    Use for batch scrapes where one league's failure should not abort the
    whole run. The tenacity-based retry policies wrap individual HTTP calls
    one level deeper.
    """
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 — boundary catch by design
        logger.exception("Failed %s: %s", label, exc)
        return None
