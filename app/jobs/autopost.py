"""Generate a sharp, discussion-worthy draft and publish it only after explicit approval."""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass
from datetime import datetime, timezone

from app import filters
from app.config import Settings
from app.jobs import is_paused
from app.llm import LLMClient, SourceSpark
from app.prompts import PostMode, get_mode, pick_distinct_modes
from app.sparks import DEFAULT_SUBREDDITS, fetch_rss_sparks, fetch_spark
from app.store import Store
from app.threads_api import ThreadsClient

logger = logging.getLogger("job.autopost")

DEFAULT_QUOTA_TOTAL = 250
QUOTA_SAFETY_MARGIN = 10
POST_SOURCE = "persona"
REPLY_SOURCE = "public_reply"


@dataclass
class DraftResult:
    post_id: int | None = None
    text: str | None = None
    error: str | None = None
    mode_label: str | None = None
    source_note: str | None = None
    source_url: str | None = None


@dataclass
class PublishResult:
    ok: bool
    detail: str


def _extract_spark_title(raw: str) -> str:
    """Pull the raw title portion from a formatted Reddit spark string for deduplication."""
    _, _, rest = raw.partition(": ")
    title = rest.split(" | ", 1)[0].strip()
    return title or raw.strip()


_UA_SUBREDDITS = frozenset({"reddit_ukr", "ukraine_ua", "finance_ukr", "ukraine"})


def _pick_search_subreddits(settings: Settings, seen_sparks: set[str] | None, count: int = 2) -> list[str]:
    """Pair one Ukrainian community with one global discussion community when available."""
    pool = settings.reddit_subreddits_list() or list(DEFAULT_SUBREDDITS)
    seen = seen_sparks or set()

    def _pick_from(items: list[str], n: int) -> list[str]:
        fresh = [s for s in items if f"sub:{s.lower()}" not in seen]
        bucket = list(fresh if len(fresh) >= n else items)
        random.shuffle(bucket)
        return bucket[:n]

    ua_pool = [s for s in pool if s.lower() in _UA_SUBREDDITS]
    global_pool = [s for s in pool if s.lower() not in _UA_SUBREDDITS]

    chosen: list[str] = []
    if count >= 2 and ua_pool and global_pool:
        chosen.extend(_pick_from(ua_pool, 1))
        chosen.extend(_pick_from(global_pool, count - 1))
    else:
        chosen.extend(_pick_from(pool, count))

    if seen_sparks is not None:
        for sub in chosen:
            seen_sparks.add(f"sub:{sub.lower()}")
    return chosen


def _normalize_spark(value: object) -> SourceSpark | None:
    if isinstance(value, SourceSpark):
        cleaned = " ".join(value.text.split())
        return SourceSpark(text=cleaned, url=value.url) if cleaned else None
    if isinstance(value, str):
        cleaned = " ".join(value.split())
        return SourceSpark(text=cleaned) if cleaned else None
    return None


async def _local_spark(
    llm: LLMClient,
    settings: Settings,
    topic: str,
    recent: list[str],
    idea: str | None,
    *,
    mode: PostMode | None = None,
    seen_sparks: set[str] | None = None,
) -> SourceSpark | None:
    """Find a real popular Reddit post/comment via OAuth or Ukrainian RSS + Google Search."""
    if idea:
        return None
    raw = None
    rss_headlines: list[str] = []
    search_subs: list[str] | None = None
    use_search = False
    if settings.spark_fetch:
        if settings.reddit_client_id and settings.reddit_client_secret:
            try:
                raw = await fetch_spark(
                    subreddits=settings.reddit_subreddits_list() or None,
                    client_id=settings.reddit_client_id,
                    client_secret=settings.reddit_client_secret,
                    user_agent=settings.reddit_user_agent,
                    exclude_titles=seen_sparks,
                )
            except Exception:
                logger.info("spark fetch failed")
            if raw and seen_sparks is not None:
                seen_sparks.add(_extract_spark_title(raw))
        if raw is None:
            try:
                rss_headlines = await fetch_rss_sparks(limit=6)
            except Exception:
                logger.info("rss sparks fetch failed")
            search_subs = _pick_search_subreddits(settings, seen_sparks, count=2)
            use_search = True

    brainstorm = getattr(llm, "brainstorm_angle", None)
    if brainstorm is None:
        return _normalize_spark(raw)
    try:
        angle = await brainstorm(
            topic=topic,
            raw=raw,
            recent=recent,
            mode=mode,
            search_subreddits=search_subs,
            rss_headlines=rss_headlines or None,
            use_search=use_search,
        )
    except Exception:
        logger.info("brainstorm failed")
        return _normalize_spark(raw)
    return _normalize_spark(angle) or _normalize_spark(raw)


def pick_topic(topics: list[str], used_recent_first: list[str]) -> str | None:
    """Prefer a topic never used; otherwise the one used longest ago.

    `used_recent_first` is ordered by last use, newest first (see Store.get_used_topics).
    """
    if not topics:
        return None
    unused = [t for t in topics if t not in used_recent_first]
    if unused:
        return random.choice(unused)
    for topic in reversed(used_recent_first):
        if topic in topics:
            return topic
    return topics[0]


async def _generate_and_store_one(
    store: Store,
    llm: LLMClient,
    settings: Settings,
    *,
    chosen: str | None,
    recent: list[str],
    liked: list[str],
    rejected: list[str],
    idea: str | None,
    spark: SourceSpark | None,
    active_mode: PostMode | None,
    sharpen: bool = False,
) -> DraftResult:
    spark_text = spark.text if spark is not None else None
    text = await llm.generate_post(
        chosen or "",
        recent,
        idea=idea,
        spark=spark_text,
        mode=active_mode,
        liked_posts=liked,
        rejected_posts=rejected,
    )
    ok, reason = filters.check_post_text(text, settings.post_max_chars)
    if not ok:
        logger.info("draft: first version rejected (%s), retrying once", reason)
        text = await llm.generate_post(
            chosen or "",
            recent,
            feedback=filters.explain_rejection(reason or ""),
            idea=idea,
            spark=spark_text,
            mode=active_mode,
            liked_posts=liked,
            rejected_posts=rejected,
        )
        ok, reason = filters.check_post_text(text, settings.post_max_chars)
    if not ok:
        await store.create_post(text, chosen, POST_SOURCE, "failed")
        logger.info("draft failed filters (%s)", reason)
        return DraftResult(error=f"чернетка не пройшла перевірку: {filters.explain_rejection(reason or '')}")

    if sharpen:
        sharpen_fn = getattr(llm, "sharpen_post", None)
        if sharpen_fn is not None:
            try:
                sharpened = await sharpen_fn(text, mode=active_mode, idea=idea)
            except Exception:
                logger.info("draft sharpen failed, keeping first version")
                sharpened = ""
            if sharpened:
                sharp_ok, sharp_reason = filters.check_post_text(sharpened, settings.post_max_chars)
                if sharp_ok:
                    text = sharpened
                else:
                    logger.info("draft sharpen rejected (%s), keeping first version", sharp_reason)

    post_id = await store.create_post(text, chosen, POST_SOURCE, "draft")
    updates: dict[str, object] = {}
    if idea:
        updates["idea"] = idea
    if spark is not None and not idea:
        updates["target_text"] = spark.text
        if spark.url:
            updates["target_permalink"] = spark.url
    if updates:
        await store.update_post(post_id, **updates)
    logger.info(
        "draft created post_id=%s mode=%s",
        post_id,
        active_mode.key if active_mode else "idea",
    )
    return DraftResult(
        post_id=post_id,
        text=text,
        mode_label=active_mode.label if active_mode else None,
        source_note=spark.text if (spark is not None and not idea) else None,
        source_url=spark.url if (spark is not None and not idea) else None,
    )


async def create_draft(
    store: Store,
    llm: LLMClient,
    settings: Settings,
    *,
    idea: str | None = None,
    topic: str | None = None,
    mode: PostMode | None = None,
    seen_sparks: set[str] | None = None,
    sharpen: bool = False,
) -> DraftResult:
    """Generate one draft and store it. Does not call the Threads publish API."""
    if is_paused(settings):
        logger.info("draft skipped: PAUSE file present")
        return DraftResult(error="бот на паузі, файл data/PAUSE")

    chosen = topic
    if not idea and not chosen:
        chosen = pick_topic(settings.niche_topics_list(), await store.get_used_topics(50))
        if chosen is None:
            return DraftResult(error="список тем порожній")

    active_mode = None if idea else (mode or get_mode(None))
    recent = await store.get_avoid_texts(10)
    liked = await store.get_texts_by_status("published", limit=5)
    rejected = await store.get_texts_by_status("rejected", limit=5)

    spark = await _local_spark(
        llm,
        settings,
        chosen or "",
        recent,
        idea,
        mode=active_mode,
        seen_sparks=seen_sparks,
    )
    return await _generate_and_store_one(
        store,
        llm,
        settings,
        chosen=chosen,
        recent=recent,
        liked=liked,
        rejected=rejected,
        idea=idea,
        spark=spark,
        active_mode=active_mode,
        sharpen=sharpen,
    )


async def create_draft_pack(
    store: Store,
    llm: LLMClient,
    settings: Settings,
    *,
    count: int = 5,
    idea: str | None = None,
) -> list[DraftResult]:
    """Generate `count` distinct drafts in parallel so all of them arrive in Telegram together."""
    if is_paused(settings):
        logger.info("draft pack skipped: PAUSE file present")
        return [DraftResult(error="бот на паузі, файл data/PAUSE")]

    topics = list(settings.niche_topics_list())
    if not idea and not topics:
        return [DraftResult(error="список тем порожній")]
    random.shuffle(topics)

    modes = [None] * count if idea else pick_distinct_modes(count)
    recent = await store.get_avoid_texts(10)
    liked = await store.get_texts_by_status("published", limit=5)
    rejected = await store.get_texts_by_status("rejected", limit=5)

    sparks: list[SourceSpark | None] = [None] * count
    if not idea and settings.spark_fetch:
        rss_headlines: list[str] = []
        try:
            rss_headlines = await fetch_rss_sparks(limit=8)
        except Exception:
            logger.info("pack rss fetch failed")
        brainstorm_pack = getattr(llm, "brainstorm_pack", None)
        if brainstorm_pack is not None:
            search_subs = _pick_search_subreddits(settings, None, count=4)
            try:
                angles = await brainstorm_pack(
                    modes=[m for m in modes if m is not None],
                    topics=topics,
                    rss_headlines=rss_headlines,
                    recent=recent,
                    search_subreddits=search_subs,
                    use_search=True,
                )
                for idx, angle in enumerate(angles[:count]):
                    sparks[idx] = _normalize_spark(angle)
            except Exception:
                logger.info("pack brainstorm failed, falling back to per-topic generation")

    async def _one(index: int) -> DraftResult:
        chosen = None if idea else topics[index % len(topics)]
        try:
            return await _generate_and_store_one(
                store,
                llm,
                settings,
                chosen=chosen,
                recent=recent,
                liked=liked,
                rejected=rejected,
                idea=idea,
                spark=sparks[index],
                active_mode=modes[index],
                sharpen=False,
            )
        except Exception as exc:
            logger.warning("pack draft %s failed (%s)", index + 1, type(exc).__name__)
            return DraftResult(error="не вдалося зібрати один із варіантів")

    return list(await asyncio.gather(*(_one(i) for i in range(count))))


async def create_reply_draft(
    store: Store,
    llm: LLMClient,
    settings: Settings,
    *,
    target_text: str,
    reply_to_id: str,
    permalink: str | None,
    hint: str | None = None,
    avoid: list[str] | None = None,
) -> DraftResult:
    """Draft a public reply. Does not publish it."""
    if is_paused(settings):
        return DraftResult(error="бот на паузі, файл data/PAUSE")

    text = await llm.generate_public_reply(target_text, hint, avoid=avoid)
    ok, reason = filters.check_reply_text(text, settings.reply_max_chars)
    if not ok:
        logger.info("reply draft rejected (%s), retrying once", reason)
        text = await llm.generate_public_reply(
            target_text, hint, feedback=filters.explain_rejection(reason or ""), avoid=avoid
        )
        ok, reason = filters.check_reply_text(text, settings.reply_max_chars)
    if not ok:
        await store.create_post(text, None, REPLY_SOURCE, "failed")
        return DraftResult(error=f"відповідь не пройшла перевірку: {filters.explain_rejection(reason or '')}")

    post_id = await store.create_post(text, None, REPLY_SOURCE, "draft")
    await store.update_post(
        post_id,
        idea=hint,
        reply_to_threads_id=reply_to_id,
        target_text=target_text,
        target_permalink=permalink,
    )
    logger.info("reply draft created post_id=%s", post_id)
    return DraftResult(post_id=post_id, text=text)


async def publish_draft(store: Store, threads: ThreadsClient, settings: Settings, post_id: int) -> PublishResult:
    """Publish a draft. A second call after success does not publish again."""
    post = await store.get_post(post_id)
    if post is None:
        return PublishResult(False, "чернетка не знайдена")
    if post["status"] != "draft":
        return PublishResult(False, "ця чернетка вже закрита")
    if is_paused(settings):
        return PublishResult(False, "бот на паузі")

    user_id = await store.get_config("user_id")
    if not user_id:
        return PublishResult(False, "акаунт ще не підключений")

    limit = await threads.get_publishing_limit(user_id)
    usage = int(limit.get("quota_usage", 0) or 0)
    total = int((limit.get("config") or {}).get("quota_total", DEFAULT_QUOTA_TOTAL) or DEFAULT_QUOTA_TOTAL)
    if usage >= total - QUOTA_SAFETY_MARGIN:
        return PublishResult(False, f"ліміт публікацій {usage}/{total}")

    if settings.dry_run:
        await store.update_post(post_id, status="dry_run")
        logger.info("[DRY_RUN] would publish post_id=%s", post_id)
        return PublishResult(True, "dry_run")

    await store.update_post(post_id, status="publishing")
    try:
        creation_id = await threads.create_container(
            user_id, post["text"], reply_to_id=post.get("reply_to_threads_id")
        )
        await store.update_post(post_id, creation_id=creation_id)
        await threads.wait_until_finished(creation_id)
        threads_id = await threads.publish(user_id, creation_id)
    except Exception as exc:
        logger.exception("publish failed post_id=%s (%s)", post_id, type(exc).__name__)
        await store.update_post(post_id, status="draft", error=type(exc).__name__)
        detail = "не вдалося опублікувати, спробуй ще раз"
        if "permission" in str(exc).lower() or "threads_keyword_search" in str(exc).lower():
            detail = "Threads не дав відповісти на чужий пост. У додатку Meta потрібен дозвіл threads_keyword_search і новий токен."
        return PublishResult(False, detail)

    await store.update_post(
        post_id,
        threads_id=threads_id,
        status="published",
        published_at=datetime.now(timezone.utc).isoformat(),
    )
    logger.info("published post_id=%s threads_id=%s", post_id, threads_id)
    return PublishResult(True, "published")
