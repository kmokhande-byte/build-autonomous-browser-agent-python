from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.publishers import (
    PublisherError,
    SchedulerAdapter,
    write_payload_document,
)

DRAFTS = [
    {
        "rank": 1,
        "title": "Local-first browser agents",
        "discussion_url": "https://example.com/item?id=1",
        "suggested_post": "Local fixtures make browser agents reproducible.",
        "hashtags": ["#Agents", "#Python"],
    },
    {
        "rank": 2,
        "title": "Deterministic replays",
        "discussion_url": "https://example.com/item?id=2",
        "suggested_post": "Replayable trajectories beat dashboards for debugging.",
        "hashtags": ["#Testing"],
    },
]

ENV = {
    "buffer": {
        "BUFFER_ACCESS_TOKEN": "buffer-token",
        "BUFFER_PROFILE_IDS": "p1, p2",
    },
    "publer": {
        "PUBLER_API_KEY": "publer-key",
        "PUBLER_ACCOUNT_IDS": "a1",
        "PUBLER_WORKSPACE_ID": "ws-1",
    },
    "feedhive": {
        "FEEDHIVE_API_KEY": "feedhive-key",
        "FEEDHIVE_CHANNEL_IDS": "c1,c2",
        "FEEDHIVE_WORKSPACE_ID": "ws-2",
    },
}


@pytest.mark.parametrize("scheduler", ["buffer", "publer", "feedhive"])
def test_missing_credentials_raise_without_network(scheduler: str) -> None:
    with pytest.raises(PublisherError, match="credentials are not set"):
        SchedulerAdapter.from_env(scheduler, environ={})


def test_unsupported_scheduler_rejected() -> None:
    with pytest.raises(PublisherError, match="Unsupported scheduler"):
        SchedulerAdapter.from_env("twitter", environ={})


def test_payload_shapes_for_each_scheduler() -> None:
    buffer = SchedulerAdapter.from_env("buffer", environ=ENV["buffer"])
    buffer_payloads = buffer.build_payloads(DRAFTS)
    assert buffer_payloads[0] == {
        "text": "Local fixtures make browser agents reproducible.\n\n#Agents #Python",
        "profile_ids": ["p1", "p2"],
        "link": "https://example.com/item?id=1",
    }

    publer = SchedulerAdapter.from_env("publer", environ=ENV["publer"])
    assert publer.headers()["Authorization"] == "Bearer publer-key"
    assert publer.headers()["Publer-Workspace-Id"] == "ws-1"
    assert publer.endpoint.endswith("/api/v1/posts/schedule")
    assert publer.build_payload(DRAFTS[0]) == {
        "title": "Local-first browser agents",
        "text": "Local fixtures make browser agents reproducible.\n\n#Agents #Python",
        "link": "https://example.com/item?id=1",
        "account_ids": ["a1"],
        "workspace_id": "ws-1",
    }

    feedhive = SchedulerAdapter.from_env("feedhive", environ=ENV["feedhive"])
    assert feedhive.headers()["X-Workspace-Id"] == "ws-2"
    assert feedhive.build_payload(DRAFTS[1]) == {
        "title": "Deterministic replays",
        "content": "Replayable trajectories beat dashboards for debugging.\n\n#Testing",
        "link": "https://example.com/item?id=2",
        "channel_ids": ["c1", "c2"],
        "workspace_id": "ws-2",
    }


def test_payload_document_never_contains_credentials(tmp_path: Path) -> None:
    adapter = SchedulerAdapter.from_env("buffer", environ=ENV["buffer"])
    path = write_payload_document(adapter, DRAFTS, tmp_path / "payloads.json")
    text = path.read_text(encoding="utf-8")
    document = json.loads(text)
    assert document["scheduler"] == "buffer"
    assert len(document["payloads"]) == 2
    assert "buffer-token" not in text


@pytest.mark.asyncio
async def test_publish_posts_each_payload_with_auth_header() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"id": f"post-{len(requests)}"})

    adapter = SchedulerAdapter.from_env("feedhive", environ=ENV["feedhive"])
    results = await adapter.publish(DRAFTS, transport=httpx.MockTransport(handler))

    assert [item["response"]["id"] for item in results] == ["post-1", "post-2"]
    assert len(requests) == 2
    for request in requests:
        assert request.headers["Authorization"] == "Bearer feedhive-key"
        assert request.headers["X-Workspace-Id"] == "ws-2"
        body: dict[str, Any] = json.loads(request.content)
        assert body["workspace_id"] == "ws-2"


@pytest.mark.asyncio
async def test_publish_reports_api_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    adapter = SchedulerAdapter.from_env("publer", environ=ENV["publer"])
    with pytest.raises(PublisherError, match="429"):
        await adapter.publish(DRAFTS, transport=httpx.MockTransport(handler))
