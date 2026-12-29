"""LLM access: post generation, editorial sharpening, and reply classification."""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

import anthropic
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.prompts import (
    PostMode,
    build_brainstorm_prompt,
    build_classify_prompt,
    build_pack_brainstorm_prompt,
    build_post_prompt,
    build_public_reply_prompt,
    build_reply_system_prompt,
    build_sharpen_prompt,
    build_system_prompt,
)

logger = logging.getLogger("llm")

DECIDE_TOOL_NAME = "decide"
# Deep thinking budget + generous output headroom for longer 2-paragraph posts and 5-item JSON packs.
POST_MAX_TOKENS = 4096
CLASSIFY_MAX_TOKENS = 400
GEMINI_THINKING_POST = {"thinking_budget": 1024}
GEMINI_THINKING_OFF = {"thinking_budget": 0}
_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_SAFE_URL_RE = re.compile(r"^https?://[^\s<>\"']+$", re.IGNORECASE)


@dataclass(frozen=True)
class SourceSpark:
    text: str
    url: str | None = None


def _clean_url(raw: object) -> str | None:
    if not raw:
        return None
    val = str(raw).strip()
    if _SAFE_URL_RE.match(val):
        return val
    return None


def _parse_angles_list(raw: str, expected: int) -> list[str]:
    return [item.text for item in _parse_source_sparks(raw, expected)]


def _parse_source_sparks(
    raw: str,
    expected: int,
    grounding_urls: list[tuple[str, str]] | None = None,
) -> list[SourceSpark]:
    text = raw.strip()
    if not text:
        return []
    items: list[SourceSpark] = []
    match = _JSON_ARRAY_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                for entry in parsed:
                    if isinstance(entry, dict):
                        st = " ".join(str(entry.get("source_text") or entry.get("text") or "").split())[:260]
                        su = _clean_url(entry.get("source_url") or entry.get("url"))
                        if st:
                            items.append(SourceSpark(text=st, url=su))
                    elif str(entry).strip():
                        items.append(SourceSpark(text=" ".join(str(entry).split())[:260]))
        except ValueError:
            pass
    if not items:
        obj_match = _JSON_OBJECT_RE.search(text)
        if obj_match:
            try:
                parsed_obj = json.loads(obj_match.group(0))
                if isinstance(parsed_obj, dict):
                    st = " ".join(str(parsed_obj.get("source_text") or parsed_obj.get("text") or "").split())[:260]
                    su = _clean_url(parsed_obj.get("source_url") or parsed_obj.get("url"))
                    if st:
                        items.append(SourceSpark(text=st, url=su))
            except ValueError:
                pass
    if not items:
        for line in text.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"«»')
            if len(cleaned) >= 12:
                items.append(SourceSpark(text=" ".join(cleaned.split())[:260]))

    items = items[:expected]
    # Attach verified grounding URLs when the model didn't include a clean URL itself.
    if grounding_urls:
        unused_urls = [uri for _, uri in grounding_urls if _clean_url(uri)]
        enriched: list[SourceSpark] = []
        url_idx = 0
        for item in items:
            if item.url:
                enriched.append(item)
            elif url_idx < len(unused_urls):
                enriched.append(SourceSpark(text=item.text, url=unused_urls[url_idx]))
                url_idx += 1
            else:
                enriched.append(item)
        return enriched
    return items


def _extract_grounding_urls(resp: Any) -> list[tuple[str, str]]:
    """Read verified (title, uri) pairs from Gemini Google Search grounding metadata."""
    urls: list[tuple[str, str]] = []
    seen: set[str] = set()
    candidates = getattr(resp, "candidates", None) or []
    for cand in candidates:
        meta = getattr(cand, "grounding_metadata", None)
        chunks = getattr(meta, "grounding_chunks", None) or []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            uri = getattr(web, "uri", None) if web is not None else None
            title = getattr(web, "title", None) if web is not None else None
            cleaned = _clean_url(uri)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                urls.append((str(title or ""), cleaned))
    return urls


def _strip_outer_quotes(text: str) -> str:
    cleaned = text.strip()
    for left, right in (('"', '"'), ("«", "»"), ("„", "“")):
        if len(cleaned) >= 2 and cleaned.startswith(left) and cleaned.endswith(right):
            return cleaned[1:-1].strip()
    return cleaned


class ReplyDecision(BaseModel):
    action: Literal["reply", "ignore", "hide_spam"]
    reason: str = Field(max_length=200)
    reply_text: str | None = Field(default=None, max_length=250)


class LLMProvider(ABC):
    """Interface every LLM backend implements."""

    @abstractmethod
    async def generate_post(self, system: str, user: str, *, use_search: bool = False) -> str: ...

    async def generate_grounded(self, system: str, user: str) -> tuple[str, list[tuple[str, str]]]:
        """Generate with Google Search and return (text, [(title, uri), ...])."""
        return await self.generate_post(system, user, use_search=True), []

    @abstractmethod
    async def classify_reply(self, system: str, user: str) -> ReplyDecision: ...


class AnthropicProvider(LLMProvider):
    def __init__(self, settings: Settings) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=settings.llm_api_key)
        self._model_post = settings.llm_model_post
        self._model_classify = settings.llm_model_classify

    async def generate_post(self, system: str, user: str, *, use_search: bool = False) -> str:
        resp = await self._client.messages.create(
            model=self._model_post,
            max_tokens=POST_MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        texts = [block.text for block in resp.content if getattr(block, "type", None) == "text"]
        return _strip_outer_quotes("".join(texts))

    async def classify_reply(self, system: str, user: str) -> ReplyDecision:
        tool: dict[str, Any] = {
            "name": DECIDE_TOOL_NAME,
            "description": "Записати рішення щодо коментаря: reply, ignore або hide_spam.",
            "input_schema": ReplyDecision.model_json_schema(),
        }
        resp = await self._client.messages.create(
            model=self._model_classify,
            max_tokens=CLASSIFY_MAX_TOKENS,
            system=system,
            tools=[tool],
            tool_choice={"type": "tool", "name": DECIDE_TOOL_NAME},
            messages=[{"role": "user", "content": user}],
        )
        tool_input: Any = None
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == DECIDE_TOOL_NAME:
                tool_input = block.input
                break
        if tool_input is None:
            logger.warning("classify: no tool_use block in response")
            return ReplyDecision(action="ignore", reason="invalid_llm_output")
        try:
            return ReplyDecision.model_validate(tool_input)
        except ValidationError:
            logger.warning("classify: tool input failed validation")
            return ReplyDecision(action="ignore", reason="invalid_llm_output")


class GeminiProvider(LLMProvider):
    def __init__(self, settings: Settings) -> None:
        from google import genai  # lazy import: only needed when LLM_PROVIDER=gemini

        # system_instruction is rejected on v1 ("Developer instruction is not enabled").
        self._client = genai.Client(
            api_key=settings.llm_api_key,
            http_options={"api_version": "v1beta"},
        )
        self._model_post = settings.llm_model_post
        self._model_classify = settings.llm_model_classify

    async def generate_post(self, system: str, user: str, *, use_search: bool = False) -> str:
        text, _ = await self._generate_raw(system, user, use_search=use_search)
        return text

    async def generate_grounded(self, system: str, user: str) -> tuple[str, list[tuple[str, str]]]:
        return await self._generate_raw(system, user, use_search=True)

    async def _generate_raw(
        self, system: str, user: str, *, use_search: bool = False
    ) -> tuple[str, list[tuple[str, str]]]:
        config: dict[str, Any] = {
            "system_instruction": system,
            "max_output_tokens": POST_MAX_TOKENS,
            "temperature": 1.0,
            "thinking_config": GEMINI_THINKING_POST,
        }
        if use_search:
            config["tools"] = [{"google_search": {}}]
        resp = await self._client.aio.models.generate_content(
            model=self._model_post,
            contents=user,
            config=config,
        )
        urls = _extract_grounding_urls(resp) if use_search else []
        return _strip_outer_quotes(resp.text or ""), urls

    async def classify_reply(self, system: str, user: str) -> ReplyDecision:
        resp = await self._client.aio.models.generate_content(
            model=self._model_classify,
            contents=user,
            config={
                "system_instruction": system,
                "max_output_tokens": CLASSIFY_MAX_TOKENS,
                "thinking_config": GEMINI_THINKING_OFF,
                "response_mime_type": "application/json",
                "response_schema": ReplyDecision,
            },
        )
        try:
            return ReplyDecision.model_validate_json(resp.text or "")
        except (ValidationError, ValueError):
            logger.warning("classify: gemini response failed validation")
            return ReplyDecision(action="ignore", reason="invalid_llm_output")


class OpenAIProvider(LLMProvider):
    """Placeholder. Structure is ready; implement when needed (LLM_PROVIDER=openai)."""

    def __init__(self, settings: Settings) -> None:
        raise NotImplementedError("OpenAI provider is not implemented yet; додати при потребі")

    async def generate_post(self, system: str, user: str, *, use_search: bool = False) -> str:
        raise NotImplementedError

    async def classify_reply(self, system: str, user: str) -> ReplyDecision:
        raise NotImplementedError


def build_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(settings)
    if settings.llm_provider == "gemini":
        return GeminiProvider(settings)
    if settings.llm_provider == "openai":
        return OpenAIProvider(settings)
    raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")


class LLMClient:
    """Facade used by jobs: builds prompts from persona and delegates to the provider."""

    def __init__(self, settings: Settings) -> None:
        self._persona = settings.account_persona
        self._system = build_system_prompt(settings.account_persona)
        self._provider = build_provider(settings)

    async def generate_public_reply(
        self,
        target_text: str,
        hint: str | None = None,
        feedback: str | None = None,
        avoid: list[str] | None = None,
    ) -> str:
        system = build_reply_system_prompt(self._persona)
        user = build_public_reply_prompt(target_text, hint, feedback, avoid)
        return await self._provider.generate_post(system, user)

    async def brainstorm_angle(
        self,
        *,
        topic: str,
        raw: str | None,
        recent: list[str],
        mode: PostMode | None = None,
        search_subreddits: list[str] | None = None,
        rss_headlines: list[str] | None = None,
        use_search: bool = False,
    ) -> SourceSpark:
        """Find one real popular Reddit post/comment with optional source link."""
        system = "Ти шукаєш один реальний популярний пост або топовий коментар на Reddit для переписування. Сам пост для Threads ще не пиши."
        grounded_search = use_search and not raw
        user = build_brainstorm_prompt(
            topic,
            raw,
            recent,
            mode=mode,
            search_subreddits=search_subreddits if grounded_search else None,
            rss_headlines=rss_headlines,
        )
        urls: list[tuple[str, str]] = []
        try:
            if grounded_search:
                line, urls = await self._provider.generate_grounded(system, user)
            else:
                line = await self._provider.generate_post(system, user, use_search=False)
        except Exception:
            if not grounded_search:
                raise
            logger.warning("brainstorm with google_search failed, falling back to rss/topic")
            fallback_user = build_brainstorm_prompt(
                topic, raw, recent, mode=mode, rss_headlines=rss_headlines
            )
            line = await self._provider.generate_post(system, fallback_user, use_search=False)
        parsed = _parse_source_sparks(line, 1, grounding_urls=urls)
        if parsed:
            return parsed[0]
        return SourceSpark(text=" ".join(line.split())[:260], url=urls[0][1] if urls else None)

    async def brainstorm_pack(
        self,
        *,
        modes: list[PostMode],
        topics: list[str],
        rss_headlines: list[str],
        recent: list[str],
        search_subreddits: list[str] | None = None,
        use_search: bool = False,
    ) -> list[SourceSpark]:
        """Find N distinct real popular Reddit posts/comments with links in one grounded call."""
        system = "Ти шукаєш реальні популярні пости й коментарі на Reddit. Поверни лише JSON-масив об'єктів {source_text, source_url}."
        user = build_pack_brainstorm_prompt(
            modes,
            topics,
            rss_headlines,
            recent,
            search_subreddits=search_subreddits if use_search else None,
        )
        urls: list[tuple[str, str]] = []
        try:
            if use_search:
                raw, urls = await self._provider.generate_grounded(system, user)
            else:
                raw = await self._provider.generate_post(system, user, use_search=False)
        except Exception:
            if not use_search:
                raise
            logger.warning("pack brainstorm with google_search failed, falling back to rss/topics")
            fallback_user = build_pack_brainstorm_prompt(modes, topics, rss_headlines, recent)
            raw = await self._provider.generate_post(system, fallback_user, use_search=False)
        return _parse_source_sparks(raw, len(modes), grounding_urls=urls)

    async def generate_post(
        self,
        topic: str,
        recent_posts: list[str],
        feedback: str | None = None,
        idea: str | None = None,
        spark: str | None = None,
        *,
        mode: PostMode | None = None,
        liked_posts: list[str] | None = None,
        rejected_posts: list[str] | None = None,
    ) -> str:
        user = build_post_prompt(
            topic,
            recent_posts,
            feedback,
            idea=idea,
            spark=spark,
            mode=mode,
            liked_posts=liked_posts,
            rejected_posts=rejected_posts,
        )
        return await self._provider.generate_post(self._system, user)

    async def sharpen_post(
        self,
        draft: str,
        *,
        mode: PostMode | None = None,
        idea: str | None = None,
    ) -> str:
        """Editorial second pass: tighten phrasing, remove AI polish, heighten debate hook."""
        user = build_sharpen_prompt(draft, mode=mode, idea=idea)
        return await self._provider.generate_post(self._system, user)

    async def classify_reply(
        self,
        post_text: str,
        reply_text: str,
        username: str,
        thread_tail: list[str],
    ) -> ReplyDecision:
        user = build_classify_prompt(post_text, reply_text, username, thread_tail)
        return await self._provider.classify_reply(self._system, user)
