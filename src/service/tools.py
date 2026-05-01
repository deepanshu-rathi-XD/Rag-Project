"""
tools.py — Agent tools: web search (AsyncDDGS) + datetime.
"""

from __future__ import annotations

import logging
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool
from ddgs import DDGS
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _format_results(query: str, results: list[dict]) -> str:
    if not results:
        return (
            f"[web_search] No results found for '{query}'. "
            "Try a shorter or more specific query."
        )

    lines = [f'Web search results for: "{query}"\n']
    for i, r in enumerate(results, 1):
        title = r.get("title", "No title").strip()
        body  = r.get("body", "").strip()
        url   = r.get("href", "")
        if len(body) > 350:
            body = body[:347] + "…"
        lines.append(f"[{i}] {title}\n    {body}\n    Source: {url}")

    lines.append(
        "\nInstruction: Synthesise the above into a clear answer. "
        "Always cite the source URL(s) you rely on."
    )
    return "\n".join(lines)


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=8),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
async def _ddgs_search(query: str, max_results: int = 5) -> list[dict]:
    """AsyncDDGS with exponential-backoff retries."""

    ddgs = DDGS()
    results = ddgs.text(query, max_results=max_results)
    return results or []


# ══════════════════════════════════════════════════════════════════════════════
# Tools
# ══════════════════════════════════════════════════════════════════════════════

@tool
async def web_search(query: str) -> str:
    """
    Search the web for current events, real-time data, or factual information
    not available in uploaded documents.

    Args:
        query: A concise, specific search query (5-10 words works best).
    """
    query = query.strip()
    if not query:
        return "[web_search] Empty query — please provide a search term."

    try:
        results = await _ddgs_search(query)
        logger.info(f"[DDGS] {len(results)} results for '{query}'")
        return _format_results(query, results)
    except Exception as exc:
        logger.error(f"[DDGS] All retries exhausted: {exc}")
        return (
            f"[web_search] Search temporarily unavailable after 3 attempts. "
            f"Error: {exc}. Please try again shortly."
        )


@tool
def get_current_datetime(timezone: str = "UTC") -> str:
    """
    Returns the current date and time in the given IANA timezone.
    Defaults to UTC.

    Args:
        timezone: IANA timezone string e.g. 'Asia/Kolkata', 'America/New_York'.
    """
    tz_label = timezone.strip() or "UTC"
    try:
        tz = ZoneInfo(tz_label)
    except (ZoneInfoNotFoundError, KeyError):
        tz = ZoneInfo("UTC")
        tz_label = f"UTC ('{timezone}' not recognised)"

    now = datetime.now(tz)
    return (
        f"Current date and time ({tz_label}):\n"
        f"  Date      : {now.strftime('%A, %d %B %Y')}\n"
        f"  Time      : {now.strftime('%I:%M:%S %p')}\n"
        f"  24-hour   : {now.strftime('%H:%M:%S')}\n"
        f"  ISO 8601  : {now.isoformat()}\n"
        f"  Day of year: {now.timetuple().tm_yday} / 365"
    )


def get_available_tools():
    return [web_search, get_current_datetime]