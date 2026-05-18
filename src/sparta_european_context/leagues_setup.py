"""Install our custom league entries into soccerdata's user config.

soccerdata loads league definitions from ``~/soccerdata/config/league_dict.json``
at import time. We *merge* — never overwrite — so that the user keeps any
prior customizations and we don't clobber soccerdata-shipped defaults.

Run via:
    uv run python -m sparta_european_context.leagues_setup

The script is idempotent: re-running with the same input is a no-op (modulo a
log line per league). If the upstream soccerdata default already covers a
league we list, our entry overrides only the fields we set.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from sparta_european_context.config import (
    CONFIG_DIR,
    SOCCERDATA_CONFIG_DIR,
    SOCCERDATA_LEAGUE_DICT,
    configure_logging,
)

logger = logging.getLogger(__name__)

OUR_LEAGUES_FILE: Path = CONFIG_DIR / "leagues.json"


def load_our_leagues(path: Path = OUR_LEAGUES_FILE) -> dict[str, dict]:
    """Load and validate the project-local league overrides.

    Strips the ``_meta`` documentation block. Validates that each entry has
    the minimum fields needed for FBref resolution.
    """
    with path.open(encoding="utf-8") as fh:
        raw = json.load(fh)

    entries = {k: v for k, v in raw.items() if not k.startswith("_")}

    required = {"FBref", "season_start", "season_end"}
    for name, conf in entries.items():
        missing = required - conf.keys()
        if missing:
            raise ValueError(f"League {name!r} missing required fields: {sorted(missing)}")

    logger.info("Loaded %d league overrides from %s", len(entries), path)
    return entries


def load_existing_user_dict(path: Path = SOCCERDATA_LEAGUE_DICT) -> dict[str, dict]:
    """Return current user-level league_dict, or {} if not present."""
    if not path.exists():
        logger.info("No user-level league_dict.json at %s (first run).", path)
        return {}
    with path.open(encoding="utf-8") as fh:
        try:
            return json.load(fh)
        except json.JSONDecodeError as exc:
            logger.error("Existing %s is not valid JSON: %s — refusing to overwrite.", path, exc)
            raise


def merge_into_user_dict(
    our_entries: dict[str, dict],
    existing: dict[str, dict],
) -> tuple[dict[str, dict], list[str], list[str]]:
    """Layer our entries on top of existing user config.

    Returns:
        (merged_dict, added_leagues, updated_leagues)
    """
    added: list[str] = []
    updated: list[str] = []
    merged = dict(existing)

    for name, conf in our_entries.items():
        if name in merged:
            if merged[name] != conf:
                updated.append(name)
            merged[name] = {**merged[name], **conf}
        else:
            added.append(name)
            merged[name] = conf

    return merged, added, updated


def install(dry_run: bool = False) -> Path:
    """Merge our leagues into the user-level soccerdata config.

    Args:
        dry_run: If True, log the diff but do not write.

    Returns:
        The path written (or the path that would have been written).
    """
    our_entries = load_our_leagues()
    existing = load_existing_user_dict()
    merged, added, updated = merge_into_user_dict(our_entries, existing)

    for league in added:
        logger.info("  + add    %s", league)
    for league in updated:
        logger.info("  ~ update %s", league)
    if not added and not updated:
        logger.info("Nothing to do — user dict already in sync.")

    if dry_run:
        logger.info("[dry-run] would write %d entries to %s", len(merged), SOCCERDATA_LEAGUE_DICT)
        return SOCCERDATA_LEAGUE_DICT

    SOCCERDATA_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with SOCCERDATA_LEAGUE_DICT.open("w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2, ensure_ascii=False)
    logger.info("Wrote %d total entries → %s", len(merged), SOCCERDATA_LEAGUE_DICT)
    return SOCCERDATA_LEAGUE_DICT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Log diff without writing to disk."
    )
    args = parser.parse_args(argv)

    configure_logging()
    try:
        install(dry_run=args.dry_run)
    except Exception:  # noqa: BLE001
        logger.exception("League install failed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
