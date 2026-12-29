"""Reddit discussion sparks stay out of the post text. They only feed a local Ukrainian debate angle."""

from __future__ import annotations

import httpx
import pytest

from app.prompts import build_brainstorm_prompt, build_post_prompt, get_mode
from app.sparks import (
    RedditSpark,
    _TOKEN_CACHE,
    fetch_spark,
    pick_best_spark,
    sparks_from_atom,
    sparks_from_listing,
    titles_from_listing,
    titles_from_rss,
)


def test_listing_keeps_ordinary_titles_and_body_snippets() -> None:
    payload = {
        "data": {
            "children": [
                {"data": {"title": "short"}},
                {
                    "data": {
                        "title": "My neighbour keeps score of who said hello first and I think I am losing",
                        "stickied": True,
                    }
                },
                {"data": {"over_18": True, "title": "A long enough title about something people argue about at dinner"}},
                {"data": {"title": "Breaking: election news from the capital today and what it means"}},
                {
                    "data": {
                        "subreddit": "unpopularopinion",
                        "title": "People here pretend a cheap watch is a personality and nobody calls it out",
                        "selftext": "Honestly half the guys at dinner keep flexing gifts they bought on credit.",
                        "score": 420,
                        "num_comments": 190,
                    }
                },
            ]
        }
    }
    assert titles_from_listing(payload) == [
        "People here pretend a cheap watch is a personality and nobody calls it out"
    ]
    sparks = sparks_from_listing(payload)
    assert len(sparks) == 1
    assert sparks[0].num_comments == 190
    formatted = sparks[0].format_for_prompt()
    assert "r/unpopularopinion (190 коментарів)" in formatted
    assert "flexing gifts" in formatted


def test_atom_fallback_parses_entries() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry><title>short</title></entry>
      <entry><title>Tipping culture has gotten completely out of hand in casual coffee shops</title></entry>
    </feed>"""
    sparks = sparks_from_atom(xml, subreddit="petpeeves")
    assert len(sparks) == 1
    assert sparks[0].subreddit == "petpeeves"
    assert "Tipping culture" in sparks[0].title


def test_pick_best_spark_excludes_seen_titles() -> None:
    first = RedditSpark(subreddit="unpopularopinion", title="First debate thread worth arguing over", num_comments=500)
    second = RedditSpark(subreddit="petpeeves", title="Second debate thread worth arguing over", num_comments=50)
    chosen = pick_best_spark([first, second], exclude_titles={first.title})
    assert chosen == second


@pytest.mark.asyncio
async def test_fetch_spark_uses_oauth_when_credentials_present() -> None:
    _TOKEN_CACHE.clear()
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/api/v1/access_token":
            assert request.headers.get("authorization", "").startswith("Basic ")
            return httpx.Response(200, json={"access_token": "reddit-tok", "expires_in": 3600})
        if request.url.host == "oauth.reddit.com":
            assert request.headers.get("authorization") == "bearer reddit-tok"
            return httpx.Response(
                200,
                json={
                    "data": {
                        "children": [
                            {
                                "data": {
                                    "subreddit": "unpopularopinion",
                                    "title": "Friends who always split the bill evenly after ordering steak are shameless",
                                    "selftext": "Every single group dinner turns awkward because nobody wants to look stingy.",
                                    "score": 800,
                                    "num_comments": 320,
                                }
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        spark = await fetch_spark(
            client=client,
            subreddits=["unpopularopinion"],
            client_id="cid",
            client_secret="csec",
        )

    assert spark is not None
    assert "320 коментарів" in spark
    assert "split the bill" in spark
    assert any("oauth.reddit.com" in u for u in seen_urls)
    _TOKEN_CACHE.clear()


def test_brainstorm_moves_a_foreign_line_home() -> None:
    prompt = build_brainstorm_prompt(
        "статус",
        "r/unpopularopinion (120 коментарів): People pretend a cheap watch is a personality",
        ["старий хід"],
        mode=get_mode("unpopular_take"),
    )
    assert "не сюжет" in prompt
    assert "українське життя" in prompt
    assert "старий хід" in prompt
    assert "не дослівний переклад" in prompt
    assert "непопулярна думка" in prompt


def test_brainstorm_google_search_prompt_focuses_on_ukraine_and_global_relevance() -> None:
    prompt = build_brainstorm_prompt(
        "гроші",
        None,
        [],
        mode=get_mode("dilemma"),
        search_subreddits=["reddit_ukr", "unpopularopinion"],
    )
    assert "site:reddit.com/r/reddit_ukr" in prompt
    assert "site:reddit.com/r/unpopularopinion" in prompt
    assert "актуальна для України" in prompt
    assert "вузькоамериканські" in prompt
    assert "природною українською" in prompt


def test_titles_from_rss_filters_war_and_recipes_keeps_culture() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>Крабовий салат на японський манер: рецепт із манго</title></item>
      <item><title>З окупації повернули ще 25 дітей і підлітків</title></item>
      <item><title>Ностальгія, стримінг і страх ризику: чому Голлівуду знову потрібен Гаррі Поттер</title></item>
    </channel></rss>"""
    titles = titles_from_rss(xml, source="УП.Життя")
    assert titles == [
        "УП.Життя: Ностальгія, стримінг і страх ризику: чому Голлівуду знову потрібен Гаррі Поттер"
    ]


def test_post_uses_the_local_angle_and_hides_the_source() -> None:
    prompt = build_post_prompt(
        "статус",
        [],
        spark="дешевий годинник, яким людина тримає статус",
        mode=get_mode("dilemma"),
    )
    assert "дешевий годинник" in prompt
    assert "іншу країну" in prompt
    assert "життєва дилема" in prompt
    post_with_idea = build_post_prompt("статус", [], idea="моя думка", spark="чуже")
    assert "чуже" not in post_with_idea
