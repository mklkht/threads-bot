"""Tests for LLM provider setup."""

from __future__ import annotations

import logging
import sys
from types import ModuleType

from app.config import Settings
from app.llm import (
    GEMINI_THINKING_OFF,
    GEMINI_THINKING_POST,
    POST_MAX_TOKENS,
    GeminiProvider,
    SourceSpark,
    _parse_angles_list,
    _parse_source_sparks,
    _strip_outer_quotes,
)
from bot import RedactSecretsFilter


def test_gemini_client_uses_v1beta(monkeypatch: object, settings: Settings) -> None:
    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    fake_genai = ModuleType("google.genai")
    fake_genai.Client = FakeClient  # type: ignore[attr-defined]
    fake_google = ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    GeminiProvider(settings)

    assert captured["http_options"] == {"api_version": "v1beta"}
    assert captured["api_key"] == "test-llm-key"


def test_log_redacts_access_token() -> None:
    record = logging.LogRecord(
        name="httpx",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="HTTP Request: %s %s",
        args=("GET", "https://graph.threads.net/v1.0/me?access_token=THAASECRET&fields=id"),
        exc_info=None,
    )
    assert RedactSecretsFilter().filter(record)
    message = record.getMessage()
    assert "THAASECRET" not in message
    assert "access_token=[redacted]" in message


def test_strip_outer_quotes() -> None:
    assert _strip_outer_quotes("«гострий пост»") == "гострий пост"
    assert _strip_outer_quotes('"гострий пост"') == "гострий пост"
    assert _strip_outer_quotes('пост про «гроші» тут') == 'пост про «гроші» тут'


def test_parse_angles_list() -> None:
    raw = '```json\n["теза один про місто", "теза два про пам\'ять"]\n```'
    assert _parse_angles_list(raw, 5) == ["теза один про місто", "теза два про пам'ять"]
    numbered = "1. перша гостра думка\n2. друга гостра думка"
    assert _parse_angles_list(numbered, 5) == ["перша гостра думка", "друга гостра думка"]


def test_parse_source_sparks_with_urls_and_grounding_fallback() -> None:
    raw = (
        '[{"source_text": "чому люди в 30 соромляться жити для себе", "source_url": "https://www.reddit.com/r/reddit_ukr/comments/abc/test"}, '
        '{"source_text": "сусіди що свердлять о 8 ранку в неділю", "source_url": ""}]'
    )
    sparks = _parse_source_sparks(
        raw,
        5,
        grounding_urls=[("Reddit", "https://www.reddit.com/r/petpeeves/comments/xyz/drill")],
    )
    assert sparks == [
        SourceSpark(
            text="чому люди в 30 соромляться жити для себе",
            url="https://www.reddit.com/r/reddit_ukr/comments/abc/test",
        ),
        SourceSpark(
            text="сусіди що свердлять о 8 ранку в неділю",
            url="https://www.reddit.com/r/petpeeves/comments/xyz/drill",
        ),
    ]


async def test_gemini_enables_thinking_for_posts_and_disables_for_classify(
    monkeypatch: object, settings: Settings
) -> None:
    calls: list[dict[str, object]] = []

    class Models:
        async def generate_content(self, **kwargs: object) -> object:
            calls.append(kwargs)

            class Response:
                text = (
                    '{"action": "ignore", "reason": "ok", "reply_text": null}'
                    if kwargs["config"].get("response_mime_type") == "application/json"  # type: ignore[union-attr]
                    else "«готовий пост»"
                )

            return Response()

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.aio = self
            self.models = Models()

    fake_genai = ModuleType("google.genai")
    fake_genai.Client = FakeClient  # type: ignore[attr-defined]
    fake_google = ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    provider = GeminiProvider(settings)
    text = await provider.generate_post("system", "user")
    assert text == "готовий пост"

    post_config = calls[0]["config"]
    assert isinstance(post_config, dict)
    assert post_config["thinking_config"] == GEMINI_THINKING_POST
    assert post_config["max_output_tokens"] == POST_MAX_TOKENS
    assert post_config["max_output_tokens"] >= 1536

    decision = await provider.classify_reply("system", "user")
    assert decision.action == "ignore"
    classify_config = calls[1]["config"]
    assert isinstance(classify_config, dict)
    assert classify_config["thinking_config"] == GEMINI_THINKING_OFF


async def test_gemini_google_search_tool_enabled_only_when_requested(
    monkeypatch: object, settings: Settings
) -> None:
    calls: list[dict[str, object]] = []

    class Models:
        async def generate_content(self, **kwargs: object) -> object:
            calls.append(kwargs)

            class Response:
                text = "теза про чайові"

            return Response()

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.aio = self
            self.models = Models()

    fake_genai = ModuleType("google.genai")
    fake_genai.Client = FakeClient  # type: ignore[attr-defined]
    fake_google = ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    provider = GeminiProvider(settings)
    await provider.generate_post("sys", "usr", use_search=True)
    await provider.generate_post("sys", "usr", use_search=False)

    assert calls[0]["config"]["tools"] == [{"google_search": {}}]  # type: ignore[index]
    assert "tools" not in calls[1]["config"]  # type: ignore[operator]
