"""Jooble jobs API client: one HTTP call, disk cache, retries, normalisation.

Design rules:
- The API key lives in the URL path, so NOTHING here ever prints or raises the
  URL or the raw exception text. Errors are reduced to a short safe message.
- Successful responses are cached on disk. That protects the call quota while
  developing and gives the demo a fallback.
- Only transient failures (timeouts, 429, 5xx) are retried, with backoff.
- A 403 whose body is an HTML page is Cloudflare's bot screen in front of the
  API, not a rejected key, and it comes and goes (seen in real testing: the
  same query returned 200, then 403, minutes apart). It is retried with a longer
  pause. A 403 with a non-HTML body is a real rejection and fails at once.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import time
from pathlib import Path

import requests

from scout import config


# Circuit breaker: after a bot-screen failure, stop calling for a while. Hammering
# a blocked endpoint wastes the user's time and can extend the block.
_blocked_until = 0.0

# How many answers came from the network vs the on-disk cache in this process.
# Saved samples report this, so a replayed run is never passed off as a live one.
STATS = {"live": 0, "cache": 0}
BLOCK_COOLDOWN_SECONDS = 120.0


class JobsAPIError(Exception):
    """A jobs API failure with a message that is safe to show (no key in it)."""


def _cache_file(keywords: str, location: str, page: int) -> Path:
    raw = f"{keywords.strip().lower()}|{location.strip().lower()}|{page}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return Path(config.CACHE_DIR) / f"jooble_{digest}.json"


def _is_html(resp) -> bool:
    headers = getattr(resp, "headers", None) or {}
    return "text/html" in str(headers.get("content-type", "")).lower()


def search_raw(keywords: str, location: str, page: int = 1, use_cache: bool = True) -> dict:
    """Return Jooble's raw JSON for one query page (from cache if we have it)."""
    cache_file = _cache_file(keywords, location, page)
    if use_cache and cache_file.exists():
        STATS["cache"] += 1
        return json.loads(cache_file.read_text(encoding="utf-8"))

    global _blocked_until
    if time.monotonic() < _blocked_until:
        raise JobsAPIError("Jooble skipped: bot screen seen moments ago (cooling down)")

    key = os.environ.get("JOOBLE_API_KEY")
    if not key:
        raise JobsAPIError("JOOBLE_API_KEY is not set")

    url = f"{config.JOOBLE_BASE_URL.rstrip('/')}/{key}"
    body = {"keywords": keywords, "location": location, "page": page}
    headers = {"User-Agent": config.USER_AGENT}

    last_problem = "unknown"
    for attempt in range(1, config.MAX_ATTEMPTS + 1):
        try:
            resp = requests.post(url, json=body, headers=headers, timeout=config.REQUEST_TIMEOUT)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_problem = type(exc).__name__  # class name only: the text holds the URL
        else:
            if resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError:
                    raise JobsAPIError("Jooble returned invalid JSON") from None
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
                STATS["live"] += 1
                return data
            if resp.status_code in (429, 500, 502, 503, 504):
                last_problem = f"HTTP {resp.status_code}"
            elif resp.status_code == 403 and _is_html(resp):
                last_problem = "HTTP 403 (bot screen in front of the API)"
                if attempt < config.MAX_ATTEMPTS:
                    time.sleep(config.BOT_SCREEN_PAUSE_SECONDS * attempt)
            else:
                # 400/401/403/404 will not fix themselves: stop immediately.
                raise JobsAPIError(f"Jooble rejected the request (HTTP {resp.status_code})")
        if attempt < config.MAX_ATTEMPTS:
            time.sleep(config.BACKOFF_SECONDS * 2 ** (attempt - 1))

    if "bot screen" in last_problem:
        _blocked_until = time.monotonic() + BLOCK_COOLDOWN_SECONDS
    raise JobsAPIError(f"Jooble unavailable after {config.MAX_ATTEMPTS} attempts ({last_problem})")


_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def _clean(value) -> str:
    """Strip HTML tags/entities and collapse whitespace; never raises."""
    if value is None:
        return ""
    text = html.unescape(_TAG.sub(" ", str(value)))
    return _SPACE.sub(" ", text).strip()


def normalise(job: dict) -> dict:
    """Map one Jooble job to our own posting shape.

    Every field uses .get(): messy or missing data must not crash the run.
    VERIFY these key names against a real response in cache/ (Day 1 task).
    """
    return {
        "id": str(job.get("id") or ""),
        "title": _clean(job.get("title")),
        "company": _clean(job.get("company")),
        "location": _clean(job.get("location")),
        "salary_text": _clean(job.get("salary")),
        "snippet": _clean(job.get("snippet")),
        "job_type": _clean(job.get("type")),
        "source": _clean(job.get("source")),
        "link": job.get("link") or "",
        "updated": job.get("updated") or "",
    }
