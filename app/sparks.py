"""Fetch discussion-worthy sparks from Reddit to inspire original Ukrainian Threads posts.

Supports Reddit OAuth2 (client_credentials) via oauth.reddit.com for reliable access
without 403/429 blocks, with a public JSON + Atom RSS fallback when credentials are
not configured yet.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html import unescape

import httpx

logger = logging.getLogger("sparks")

DEFAULT_USER_AGENT = "python:threads-bot:v2.0 (by /u/threads_bot_reader)"

# Fast, open Ukrainian cultural/lifestyle/community RSS feeds (no auth, no 403/429).
UKRAINIAN_RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("УП.Життя", "https://life.pravda.com.ua/rss/"),
    ("DOU", "https://dou.ua/forums/feed/"),
)

# Curated discussion & debate-heavy subreddits (life, habits, dilemmas, unpopular takes).
DEFAULT_SUBREDDITS: tuple[str, ...] = (
    "reddit_ukr",
    "Ukraine_UA",
    "finance_ukr",
    "unpopularopinion",
    "TrueUnpopularOpinion",
    "changemyview",
    "AskReddit",
    "petpeeves",
    "AmItheAsshole",
    "AskEurope",
)

# Backwards-compatible alias kept for any callers inspecting the default list.
PLACES: tuple[tuple[str, str], ...] = tuple((sub, f"r/{sub}") for sub in DEFAULT_SUBREDDITS)

_SKIP = re.compile(
    r"https?://|\[removed\]|\[deleted\]|"
    r"\b(breaking|killed|shooting|war|election|trump|biden|putin|crypto|bitcoin|airdrop|megathread)\b|"
    r"(окупац|військов|обстріл|ракет|шахед|фронт|зсу|рф|путін|кремл|вразливост|рецепт|салат|затримала|загибл|загинув|поранен)",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

MAX_BODY_CHARS = 280
MIN_TITLE_CHARS = 30
MAX_TITLE_CHARS = 220
PUBLIC_TRY_SUBS = 3
OAUTH_TRY_SUBS = 3


@dataclass(frozen=True)
class RedditSpark:
    subreddit: str
    title: str
    body: str = ""
    score: int = 0
    num_comments: int = 0

    def format_for_prompt(self) -> str:
        header = f"r/{self.subreddit}"
        if self.num_comments > 0:
            header = f"{header} ({self.num_comments} коментарів)"
        text = f"{header}: {self.title}"
        if self.body:
            text = f"{text} | Деталі суперечки: {self.body}"
        return text


class _OAuthTokenCache:
    """In-memory cache for Reddit application-only OAuth2 bearer token."""

    def __init__(self) -> None:
        self._token: str | None = None
        self._expires_at: float = 0.0
        self._client_id: str | None = None

    def get(self, client_id: str) -> str | None:
        if self._token and self._client_id == client_id and time.monotonic() < self._expires_at:
            return self._token
        return None

    def set(self, client_id: str, token: str, expires_in: int) -> None:
        self._client_id = client_id
        self._token = token
        self._expires_at = time.monotonic() + max(expires_in - 60, 60)

    def clear(self) -> None:
        self._token = None
        self._expires_at = 0.0
        self._client_id = None


_TOKEN_CACHE = _OAuthTokenCache()


def _clean_body(raw: str) -> str:
    if not raw:
        return ""
    text = unescape(raw)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = " ".join(text.split())
    if not text or _SKIP.search(text):
        return ""
    if len(text) > MAX_BODY_CHARS:
        text = text[: MAX_BODY_CHARS - 1].rsplit(" ", 1)[0] + "…"
    return text


def _usable_title(title: str) -> bool:
    if len(title) < MIN_TITLE_CHARS or len(title) > MAX_TITLE_CHARS:
        return False
    return _SKIP.search(title) is None


def sparks_from_listing(payload: object, subreddit: str = "") -> list[RedditSpark]:
    """Extract discussion-worthy posts from a Reddit JSON listing."""
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    if not isinstance(data, dict):
        return []
    children = data.get("children")
    if not isinstance(children, list):
        return []

    sparks: list[RedditSpark] = []
    for child in children:
        if not isinstance(child, dict):
            continue
        post = child.get("data")
        if not isinstance(post, dict):
            continue
        if post.get("stickied") or post.get("over_18"):
            continue
        title = " ".join(str(post.get("title") or "").split())
        if not _usable_title(title):
            continue
        sub = str(post.get("subreddit") or subreddit or "reddit")
        body = _clean_body(str(post.get("selftext") or ""))
        score = int(post.get("score") or 0)
        num_comments = int(post.get("num_comments") or 0)
        sparks.append(
            RedditSpark(
                subreddit=sub,
                title=title,
                body=body,
                score=score,
                num_comments=num_comments,
            )
        )
    return sparks


def titles_from_listing(payload: object) -> list[str]:
    """Pull ordinary post titles out of a Reddit listing."""
    return [spark.title for spark in sparks_from_listing(payload)]


def titles_from_rss(xml_text: str, source: str = "") -> list[str]:
    """Extract non-news cultural/human discussion titles from an RSS 2.0 feed."""
    if not xml_text or not xml_text.strip().startswith("<"):
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    results: list[str] = []
    for item in root.findall(".//item/title"):
        if not item.text:
            continue
        title = " ".join(unescape(item.text).split())
        if len(title) < 20 or len(title) > MAX_TITLE_CHARS:
            continue
        if _SKIP.search(title):
            continue
        results.append(f"{source}: {title}" if source else title)
    return results


async def fetch_rss_sparks(
    client: httpx.AsyncClient | None = None,
    *,
    feeds: tuple[tuple[str, str], ...] = UKRAINIAN_RSS_FEEDS,
    limit: int = 8,
) -> list[str]:
    """Fetch fresh Ukrainian cultural & community headlines in parallel (<1s, no auth)."""
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(4.5, connect=3.0))

    async def _one(source: str, url: str) -> list[str]:
        try:
            resp = await http.get(url, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code >= 400:
                return []
            return titles_from_rss(resp.text, source=source)
        except httpx.HTTPError:
            return []

    try:
        batches = await asyncio.gather(*(_one(src, url) for src, url in feeds))
    finally:
        if owns_client:
            await http.aclose()

    combined: list[str] = []
    for batch in batches:
        combined.extend(batch[:6])
    random.shuffle(combined)
    return combined[:limit]


def sparks_from_atom(xml_text: str, subreddit: str = "") -> list[RedditSpark]:
    """Extract posts from a public Reddit Atom RSS feed."""
    if not xml_text or not xml_text.strip().startswith("<"):
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    sparks: list[RedditSpark] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        title_el = entry.find("atom:title", _ATOM_NS)
        if title_el is None or not title_el.text:
            continue
        title = " ".join(unescape(title_el.text).split())
        if not _usable_title(title):
            continue
        sparks.append(RedditSpark(subreddit=subreddit or "reddit", title=title))
    return sparks


def pick_best_spark(
    sparks: list[RedditSpark],
    exclude_titles: set[str] | None = None,
) -> RedditSpark | None:
    """Pick a lively discussion thread, weighted toward high comment activity."""
    excluded = {t.lower() for t in (exclude_titles or set())}
    candidates = [s for s in sparks if s.title.lower() not in excluded]
    if not candidates:
        return None
    # Sort by discussion energy (comments matter more than passive upvotes) and sample from top pool.
    ranked = sorted(
        candidates,
        key=lambda s: (s.num_comments * 2 + min(s.score, 2000) // 10),
        reverse=True,
    )
    top_pool = ranked[:8]
    weights = [max(1, s.num_comments + 10) for s in top_pool]
    return random.choices(top_pool, weights=weights, k=1)[0]


async def _get_oauth_token(
    http: httpx.AsyncClient,
    client_id: str,
    client_secret: str,
    user_agent: str,
) -> str | None:
    cached = _TOKEN_CACHE.get(client_id)
    if cached:
        return cached
    try:
        resp = await http.post(
            "https://www.reddit.com/api/v1/access_token",
            auth=(client_id, client_secret),
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": user_agent},
        )
        if resp.status_code >= 400:
            logger.warning("reddit oauth token failed status=%s", resp.status_code)
            return None
        payload = resp.json()
        token = str(payload.get("access_token") or "")
        expires_in = int(payload.get("expires_in") or 3600)
        if not token:
            logger.warning("reddit oauth response missing access_token")
            return None
        _TOKEN_CACHE.set(client_id, token, expires_in)
        return token
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("reddit oauth token error (%s)", type(exc).__name__)
        return None


async def _fetch_sub_oauth(
    http: httpx.AsyncClient,
    subreddit: str,
    token: str,
    user_agent: str,
) -> list[RedditSpark]:
    sort = random.choices(("top", "hot"), weights=(3, 1), k=1)[0]
    params = {"limit": "25"}
    if sort == "top":
        params["t"] = "week"
    url = f"https://oauth.reddit.com/r/{subreddit}/{sort}"
    try:
        resp = await http.get(
            url,
            params=params,
            headers={"Authorization": f"bearer {token}", "User-Agent": user_agent},
        )
        if resp.status_code == 401:
            _TOKEN_CACHE.clear()
            logger.warning("reddit oauth token expired or rejected status=401")
            return []
        if resp.status_code >= 400:
            logger.info("reddit oauth r/%s status=%s", subreddit, resp.status_code)
            return []
        return sparks_from_listing(resp.json(), subreddit=subreddit)
    except (httpx.HTTPError, ValueError):
        logger.info("reddit oauth r/%s failed", subreddit)
        return []


async def _fetch_sub_public(
    http: httpx.AsyncClient,
    subreddit: str,
    user_agent: str,
) -> tuple[list[RedditSpark], int | None]:
    headers = {"User-Agent": user_agent}
    last_status: int | None = None
    # Try public JSON first, then Atom RSS as fallback.
    for url, is_atom in (
        (f"https://www.reddit.com/r/{subreddit}/top.json?t=week&limit=25", False),
        (f"https://www.reddit.com/r/{subreddit}/top/.rss?t=week", True),
    ):
        try:
            resp = await http.get(url, headers=headers)
            last_status = resp.status_code
            if resp.status_code >= 400:
                continue
            sparks = (
                sparks_from_atom(resp.text, subreddit=subreddit)
                if is_atom
                else sparks_from_listing(resp.json(), subreddit=subreddit)
            )
            if sparks:
                return sparks, resp.status_code
        except (httpx.HTTPError, ValueError):
            continue
    return [], last_status


async def fetch_spark(
    client: httpx.AsyncClient | None = None,
    *,
    subreddits: list[str] | None = None,
    client_id: str | None = None,
    client_secret: str | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
    exclude_titles: set[str] | None = None,
) -> str | None:
    """Fetch one discussion-worthy Reddit post formatted as prompt fuel, or None."""
    pool = list(subreddits) if subreddits else list(DEFAULT_SUBREDDITS)
    if not pool:
        return None
    random.shuffle(pool)

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0))
    try:
        if client_id and client_secret:
            token = await _get_oauth_token(http, client_id, client_secret, user_agent)
            if token:
                for sub in pool[:OAUTH_TRY_SUBS]:
                    sparks = await _fetch_sub_oauth(http, sub, token, user_agent)
                    chosen = pick_best_spark(sparks, exclude_titles=exclude_titles)
                    if chosen is not None:
                        logger.info(
                            "reddit spark (oauth) r/%s comments=%s",
                            chosen.subreddit,
                            chosen.num_comments,
                        )
                        return chosen.format_for_prompt()

        blocked_statuses: set[int] = set()
        for sub in pool[:PUBLIC_TRY_SUBS]:
            sparks, status = await _fetch_sub_public(http, sub, user_agent)
            if status in (403, 429):
                blocked_statuses.add(status)
            chosen = pick_best_spark(sparks, exclude_titles=exclude_titles)
            if chosen is not None:
                logger.info("reddit spark (public) r/%s", chosen.subreddit)
                return chosen.format_for_prompt()

        if blocked_statuses and not (client_id and client_secret):
            logger.warning(
                "reddit public endpoints blocked (%s); set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in .env",
                sorted(blocked_statuses),
            )
        return None
    finally:
        if owns_client:
            await http.aclose()
