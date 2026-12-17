from __future__ import annotations

import csv
import json
from datetime import datetime, timezone

import pytest

from examples.trend_drafter import (
    build_goal,
    export_drafts,
    extract_drafts,
)


def _sample_answer() -> str:
    drafts = [
        {
            "rank": 2,
            "title": "Second discussion",
            "url": "https://example.com/second",
            "discussion_url": "https://news.ycombinator.com/item?id=2",
            "summary": "Two sentences about the second discussion.",
            "key_arguments": ["Point A", "Point B"],
            "suggested_post": "Why the second discussion matters for builders.",
            "hashtags": "#Tech, #AI",
        },
        {
            "rank": 1,
            "title": "First discussion",
            "url": "https://example.com/first",
            "discussion_url": "https://news.ycombinator.com/item?id=1",
            "summary": "Two sentences about the first discussion.",
            "key_arguments": "First point\nSecond point",
            "suggested_post": "Why the first discussion matters for builders.",
            "hashtags": ["startups", "#Engineering"],
        },
        {
            "rank": 3,
            "title": "Third discussion",
            "url": "https://example.com/third",
            "discussion_url": "https://news.ycombinator.com/item?id=3",
            "summary": "Two sentences about the third discussion.",
            "key_arguments": ["Point C"],
            "suggested_post": "Why the third discussion matters for builders.",
            "hashtags": [],
        },
        {
            "rank": 4,
            "title": "Fourth discussion",
            "url": "https://example.com/fourth",
            "discussion_url": "https://news.ycombinator.com/item?id=4",
            "summary": "Dropped because only three drafts are requested.",
            "key_arguments": ["Point D"],
            "suggested_post": "Fourth.",
            "hashtags": [],
        },
    ]
    return "```json\n" + json.dumps({"drafts": drafts}) + "\n```"


def test_extract_drafts_orders_limits_and_normalises_fields() -> None:
    drafts = extract_drafts(_sample_answer())
    assert [draft.rank for draft in drafts] == [1, 2, 3]
    assert [draft.title for draft in drafts] == [
        "First discussion",
        "Second discussion",
        "Third discussion",
    ]
    assert drafts[0].key_arguments == ["First point", "Second point"]
    assert drafts[0].hashtags == ["#startups", "#Engineering"]
    assert drafts[1].hashtags == ["#Tech", "#AI"]
    assert drafts[0].handoff_text == (
        "Why the first discussion matters for builders. #startups #Engineering"
    )
    assert drafts[0].handoff_link == "https://example.com/first"


def test_extract_drafts_rejects_missing_list() -> None:
    with pytest.raises(ValueError, match="drafts"):
        extract_drafts('{"answer":"nothing useful"}')


def test_export_drafts_writes_json_and_csv_handoff_files(tmp_path) -> None:
    drafts = extract_drafts(_sample_answer())
    moment = datetime(2026, 12, 17, 9, 30, 15, tzinfo=timezone.utc)
    json_path, csv_path = export_drafts(drafts, tmp_path, generated_at=moment, topic="AI tools")

    assert json_path.name == "posts_20261217T093015Z.json"
    assert csv_path.name == "posts_20261217T093015Z.csv"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["count"] == 3
    assert payload["topic"] == "AI tools"
    assert payload["handoff"]["text_field"] == "handoff_text"
    assert [item["rank"] for item in payload["drafts"]] == [1, 2, 3]
    assert payload["drafts"][0]["handoff_text"].endswith("#startups #Engineering")
    assert payload["drafts"][0]["handoff_link"] == "https://example.com/first"

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert rows[0]["title"] == "First discussion"
    assert rows[0]["key_arguments"] == "First point | Second point"
    assert rows[0]["handoff_link"] == "https://example.com/first"
    assert rows[1]["hashtags"] == "#Tech #AI"


def test_build_goal_requests_three_structured_drafts() -> None:
    goal = build_goal("https://news.ycombinator.com/", "AI agents")
    assert "https://news.ycombinator.com/" in goal
    assert "top 3" in goal
    assert "action=done" in goal
    assert '"drafts"' in goal
    assert "AI agents" in goal
