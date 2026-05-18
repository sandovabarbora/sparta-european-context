"""Offline tests for the auth module — no network calls."""

from __future__ import annotations

from pathlib import Path

import pytest

from sparta_european_context import auth


def test_read_cookie_missing_returns_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARTA_FBREF_COOKIE_FILE", str(tmp_path / "missing.txt"))
    assert auth.read_cookie() is None
    assert auth.authed_headers() is None
    assert auth.has_auth() is False


def test_read_cookie_strips_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A user who pastes the full ``Cookie: <value>`` header line still works."""
    cookie_file = tmp_path / "fbref_cookie.txt"
    cookie_file.write_text("Cookie: foo=bar; baz=qux\n", encoding="utf-8")
    monkeypatch.setenv("SPARTA_FBREF_COOKIE_FILE", str(cookie_file))

    assert auth.read_cookie() == "foo=bar; baz=qux"


def test_authed_headers_includes_browser_ua(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cookie_file = tmp_path / "fbref_cookie.txt"
    cookie_file.write_text("session=abc123", encoding="utf-8")
    monkeypatch.setenv("SPARTA_FBREF_COOKIE_FILE", str(cookie_file))

    headers = auth.authed_headers()
    assert headers is not None
    assert headers["Cookie"] == "session=abc123"
    assert "Chrome" in headers["User-Agent"]
    assert headers["Accept-Language"].startswith("en-US")


def test_parsed_cookies_splits_into_dicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cookie_file = tmp_path / "fbref_cookie.txt"
    cookie_file.write_text("access_token=eyJ123; cf_clearance=abc; _ga=GA1", encoding="utf-8")
    monkeypatch.setenv("SPARTA_FBREF_COOKIE_FILE", str(cookie_file))

    parsed = auth.parsed_cookies()
    assert len(parsed) == 3
    names = [c["name"] for c in parsed]
    assert names == ["access_token", "cf_clearance", "_ga"]
    assert parsed[0]["value"] == "eyJ123"
    # All cookies default to the SR family domain
    assert all(c["domain"] == ".sports-reference.com" for c in parsed)
    assert all(c["path"] == "/" for c in parsed)


def test_parsed_cookies_ignores_malformed_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trailing semicolon or stray token shouldn't crash the parser."""
    cookie_file = tmp_path / "fbref_cookie.txt"
    cookie_file.write_text("foo=bar; ;orphan; baz=qux;", encoding="utf-8")
    monkeypatch.setenv("SPARTA_FBREF_COOKIE_FILE", str(cookie_file))

    names = [c["name"] for c in auth.parsed_cookies()]
    assert names == ["foo", "baz"]


def test_require_raises_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARTA_FBREF_COOKIE_FILE", str(tmp_path / "missing.txt"))
    with pytest.raises(FileNotFoundError):
        auth.authed_headers(require=True)


def test_empty_cookie_file_treated_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cookie_file = tmp_path / "empty.txt"
    cookie_file.write_text("   \n   \n", encoding="utf-8")
    monkeypatch.setenv("SPARTA_FBREF_COOKIE_FILE", str(cookie_file))
    assert auth.read_cookie() is None
