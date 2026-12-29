"""LLM access: post generation, editorial sharpening, and reply classification."""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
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
# Quality-first: deep thinking budget + generous output headroom so drafts never truncate.
POST_MAX_TOKENS = 4096
CLASSIFY_MAX_TOKENS = 400
GEMINI_THINKING_POST = {"thinking_budget": 2048}
GEMINI_THINKING_OFF = {"thinking_budget": 0}
_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _parse_angles_list(raw: str, expected: int) -> list[str]:
    text = raw.strip()
    if not text:
        return []
    match = _JSON_ARRAY_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                items = [" ".join(str(x).split())[:260] for x in parsed if str(x).strip()]
                if items:
                    return items[:expected]
        except ValueError:
            pass
    # Fallback: line-by-line parsing if the model ignored JSON formatting.
    lines: list[str] = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"«»')
        if len(cleaned) >= 12:
            lines.append(" ".join(cleaned.split())[:260])
    return lines[:expected]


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
        return _strip_outer_quotes(resp.text or "")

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
    ) -> str:
        """Pick one sharp Ukrainian debate thesis. The post itself is a later call."""
        system = "Ти збираєш одну гостру, неочевидну дискусійну зачіпку для Threads. Сам пост не пиши."
        user = build_brainstorm_prompt(
            topic,
            raw,
            recent,
            mode=mode,
            search_subreddits=search_subreddits if (use_search and not raw) else None,
            rss_headlines=rss_headlines,
        )
        try:
            line = await self._provider.generate_post(system, user, use_search=use_search and not raw)
        except Exception:
            if not (use_search and not raw):
                raise
            logger.warning("brainstorm with google_search failed, falling back to rss/topic")
            fallback_user = build_brainstorm_prompt(
                topic, raw, recent, mode=mode, rss_headlines=rss_headlines
            )
            line = await self._provider.generate_post(system, fallback_user, use_search=False)
        return " ".join(line.split())[:260]

    async def brainstorm_pack(
        self,
        *,
        modes: list[PostMode],
        topics: list[str],
        rss_headlines: list[str],
        recent: list[str],
        search_subreddits: list[str] | None = None,
        use_search: bool = False,
    ) -> list[str]:
        """Generate N distinct, non-banal debate angles in a single grounded call for /pack."""
        system = "Ти редактор Threads. Поверни лише JSON-масив коротких гострих тез українською."
        user = build_pack_brainstorm_prompt(
            modes,
            topics,
            rss_headlines,
            recent,
            search_subreddits=search_subreddits if use_search else None,
        )
        try:
            raw = await self._provider.generate_post(system, user, use_search=use_search)
        except Exception:
            if not use_search:
                raise
            logger.warning("pack brainstorm with google_search failed, falling back to rss/topics")
            fallback_user = build_pack_brainstorm_prompt(modes, topics, rss_headlines, recent)
            raw = await self._provider.generate_post(system, fallback_user, use_search=False)
        return _parse_angles_list(raw, len(modes))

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
