"""FBref Pro / Stathead session cookie injection.

FBref's free tier blanks the advanced stats tables (xG, progressive
passes, pressures, etc.) for logged-out users. With a paid Stathead
subscription, those tables are served populated — provided the
browser session is logged in.

**Architecture note**: soccerdata 1.9.0's ``FBref`` class extends
``BaseSeleniumReader``, which runs a real undetected-chromedriver
instance. Cookies can't be passed via constructor headers — they have
to be injected into the live browser via ``driver.add_cookie()`` after
an initial navigation to establish the cookie domain context.

Cookie source:
    File at ``~/.config/sparta-european-context/fbref_cookie.txt``
    containing the raw value of the ``Cookie:`` HTTP header (one line,
    no ``Cookie: `` prefix). Extract from a logged-in browser via
    DevTools → Network → first fbref.com request → Request Headers,
    OR via a HAR export of a logged-in browsing session.

Usage:
    >>> import soccerdata as sd
    >>> from sparta_european_context.auth import authenticate_reader
    >>> reader = sd.FBref(leagues=..., seasons=...)
    >>> authenticate_reader(reader)   # no-op if cookie file missing
    >>> df = reader.read_team_season_stats(stat_type='shooting')

The file path is overridable via the ``SPARTA_FBREF_COOKIE_FILE`` env
var (used by tests with fixture cookies).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_COOKIE_FILE: Path = Path.home() / ".config" / "sparta-european-context" / "fbref_cookie.txt"

# Real Chrome UA — pairs with the cookie for a consistent browser-like
# fingerprint. Cloudflare scores naked custom UAs as bot.
_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/133.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
}


def cookie_path() -> Path:
    """Resolve the cookie file path (env override → default)."""
    override = os.environ.get("SPARTA_FBREF_COOKIE_FILE")
    if override:
        return Path(override).expanduser()
    return DEFAULT_COOKIE_FILE


def read_cookie(path: Path | None = None) -> str | None:
    """Return the cookie string, or None if file missing / empty.

    Trims surrounding whitespace and a leading ``Cookie: `` prefix in
    case the user copied the full header line by mistake.
    """
    path = path or cookie_path()
    if not path.exists():
        return None
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    if raw.lower().startswith("cookie:"):
        raw = raw[len("cookie:"):].strip()
    return raw


def authed_headers(require: bool = False) -> dict[str, str] | None:
    """Return a header dict with the Stathead cookie + browser headers.

    Args:
        require: If True, raise FileNotFoundError when the cookie file
            is missing instead of returning None. Use this in fetch
            paths that *must* have auth (e.g. the full make fetch-all
            after Pro signup).

    Returns:
        dict ready to pass as ``headers=`` to ``soccerdata.FBref(...)``
        or ``tls_requests.Client(...)``, or None when no cookie exists
        and ``require=False``.
    """
    cookie = read_cookie()
    if cookie is None:
        if require:
            raise FileNotFoundError(
                f"FBref Pro cookie not found at {cookie_path()}. "
                "Create it from a logged-in browser session — see STATUS.md."
            )
        logger.info(
            "No FBref Pro cookie at %s — proceeding without auth (advanced "
            "stats will be blanked).",
            cookie_path(),
        )
        return None

    headers = dict(_BROWSER_HEADERS)
    headers["Cookie"] = cookie
    logger.info(
        "FBref Pro cookie loaded (%d chars) from %s", len(cookie), cookie_path()
    )
    return headers


def has_auth() -> bool:
    """Cheap boolean check — useful for branching in tests."""
    return read_cookie() is not None


# ---------------------------------------------------------------------------
# Selenium cookie injection (for soccerdata.FBref's undetected-chromedriver)
# ---------------------------------------------------------------------------


def parsed_cookies(
    cookie_str: str | None = None,
    domain: str = ".sports-reference.com",
) -> list[dict[str, str]]:
    """Split a raw Cookie-header string into per-cookie dicts for Selenium.

    Selenium's ``driver.add_cookie()`` takes one cookie at a time as a
    dict ``{"name", "value", "domain", "path"}``.

    Args:
        cookie_str: Raw Cookie header value. Defaults to ``read_cookie()``.
        domain: Cookie domain. Default ``.sports-reference.com`` covers the
            SR-family subdomains. For ``fbref.com`` (separate registrable
            domain), call again with ``domain="fbref.com"`` and reinject.
    """
    raw = cookie_str if cookie_str is not None else read_cookie()
    if not raw:
        return []

    cookies = []
    for chunk in raw.split(";"):
        chunk = chunk.strip()
        if "=" not in chunk:
            continue
        name, _, value = chunk.partition("=")
        cookies.append({
            "name": name.strip(),
            "value": value.strip(),
            "domain": domain,
            "path": "/",
        })
    return cookies


# fbref.com is a SEPARATE registrable domain from sports-reference.com —
# cookies set on one don't apply to the other. Stathead's JWT auth needs
# to be planted on each SR-family domain we'll hit.
_AUTH_DOMAINS: tuple[tuple[str, str], ...] = (
    ("https://www.sports-reference.com/", ".sports-reference.com"),
    ("https://fbref.com/", "fbref.com"),
    ("https://stathead.com/", ".stathead.com"),
)


def _inject_cookies_for_domain(driver, navigate_url: str, domain: str) -> int:
    """Navigate to ``navigate_url`` then add all cookies bound to ``domain``."""
    try:
        driver.get(navigate_url)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Navigation to %s failed: %s", navigate_url, exc)
        return 0

    added = 0
    for c in parsed_cookies(domain=domain):
        try:
            driver.add_cookie(c)
            added += 1
        except Exception:  # noqa: BLE001
            # Most failures here are "Domain does not match" — silent skip,
            # we don't need the warning for every cookie that's foreign.
            pass
    return added


def authenticate_reader(reader) -> bool:
    """Inject auth cookies into a soccerdata.FBref reader's Selenium driver.

    Must be called *after* the reader has been initialized (which spawns
    the headless browser) and *before* any ``read_*`` call. Plants cookies
    on each SR-family domain because cookies don't cross registrable
    domains (fbref.com vs sports-reference.com vs stathead.com).

    Returns:
        True if at least one cookie was injected somewhere. False if no
        cookie file present (caller still works, just without auth).
    """
    if not has_auth():
        return False

    driver = getattr(reader, "_driver", None)
    if driver is None:
        logger.warning(
            "Reader has no _driver attribute — cannot inject cookies. "
            "Did the WebDriver fail to start?"
        )
        return False

    total_added = 0
    per_domain: list[tuple[str, int]] = []
    for url, domain in _AUTH_DOMAINS:
        n = _inject_cookies_for_domain(driver, url, domain)
        per_domain.append((domain, n))
        total_added += n

    summary = ", ".join(f"{d}={n}" for d, n in per_domain)
    logger.info("Cookie injection: %d total (%s)", total_added, summary)
    return total_added > 0
