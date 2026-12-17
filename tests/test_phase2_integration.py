from __future__ import annotations

import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import pytest

from examples.trend_drafter import export_drafts, extract_drafts
from src.driver import BrowserDriver
from src.executor import AgentExecutor
from src.perception import Observation, Perception
from src.publishers import SchedulerAdapter, write_payload_document
from src.schemas import AgentStepDecision

FIXTURE_SITE = Path(__file__).resolve().parent / "fixtures" / "site"

FINAL_DRAFTS = {
    "drafts": [
        {
            "rank": 1,
            "title": "Show HN: Local-first browser agents",
            "url": "http://127.0.0.1/thread1.html",
            "discussion_url": "http://127.0.0.1/thread1.html",
            "summary": "Local pages make agent runs reproducible.",
            "key_arguments": ["Runs stay cheap", "Selector recovery matters"],
            "suggested_post": "Local-first browser agents are reproducible by design.",
            "hashtags": ["#Agents"],
        },
        {
            "rank": 2,
            "title": "Why deterministic replays beat dashboards",
            "url": "http://127.0.0.1/thread2.html",
            "discussion_url": "http://127.0.0.1/thread2.html",
            "summary": "Trajectories with screenshots debug better than charts.",
            "key_arguments": ["Replays are inspectable"],
            "suggested_post": "Deterministic replays beat dashboards for debugging agents.",
            "hashtags": ["#Testing"],
        },
    ]
}


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


@pytest.fixture
def fixture_site():
    handler = partial(_QuietHandler, directory=str(FIXTURE_SITE))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


class _FixtureResearchBrain:
    """Deterministic script that exercises click, navigate, and done on fixtures."""

    last_usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "cost_usd": 0.0}

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.step = 0

    def build_system_prompt(
        self,
        goal: str,
        observation: Observation,
        history: Sequence[dict[str, Any]] = (),
        *,
        is_final_step: bool = False,
    ) -> str:
        return goal

    async def decide(
        self,
        goal: str,
        observation: Observation,
        history: Sequence[dict[str, Any]] = (),
        *,
        is_final_step: bool = False,
    ) -> AgentStepDecision:
        self.step += 1
        if self.step == 1:
            link = next(el for el in observation.elements if el.text.startswith("Show HN"))
            return AgentStepDecision(
                thought="Open the first discussion", action="click", element_id=link.id
            )
        if self.step == 2:
            assert "thread1" in observation.url
            return AgentStepDecision(
                thought="Go back to the list", action="navigate", url=f"{self.base_url}/index.html"
            )
        if self.step == 3:
            link = next(el for el in observation.elements if el.text.startswith("Why deterministic"))
            return AgentStepDecision(
                thought="Open the second discussion", action="click", element_id=link.id
            )
        assert "thread2" in observation.url
        return AgentStepDecision(
            thought="Both threads reviewed; emit drafts.",
            action="done",
            final_answer=json.dumps(FINAL_DRAFTS),
        )


@pytest.mark.asyncio
async def test_fixture_site_research_to_scheduler_payloads(
    fixture_site: str, tmp_path: Path
) -> None:
    driver = BrowserDriver(headless=True, allowed_domains=["127.0.0.1"], no_sandbox=True)
    await driver.start()
    try:
        perception = Perception(driver, tmp_path / "run", max_elements=100, draw_som=True)
        executor = AgentExecutor(
            driver,
            perception,
            _FixtureResearchBrain(fixture_site),
            allowed_domains=["127.0.0.1"],
            max_steps=6,
            timeout_sec=30.0,
            action_settle_sec=0.05,
            wait_sec=0.05,
        )
        result = await executor.run(
            "Research the two fixture discussions and emit drafts.",
            f"{fixture_site}/index.html",
        )
    finally:
        await driver.close()

    assert result.status == "completed", result.error
    assert [record.action for record in result.steps] == [
        "click",
        "navigate",
        "click",
        "done",
    ]
    assert all(record.result_ok for record in result.steps)

    drafts = extract_drafts(result.final_answer or "")
    assert [draft.title for draft in drafts] == [
        "Show HN: Local-first browser agents",
        "Why deterministic replays beat dashboards",
    ]

    json_path, csv_path = export_drafts(drafts, tmp_path / "drafts")
    assert json_path.is_file() and csv_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded["drafts"]) == 2

    env = {
        "BUFFER_ACCESS_TOKEN": "token",
        "BUFFER_PROFILE_IDS": "profile-1",
        "PUBLER_API_KEY": "key",
        "PUBLER_ACCOUNT_IDS": "account-1",
        "PUBLER_WORKSPACE_ID": "ws-1",
        "FEEDHIVE_API_KEY": "key",
        "FEEDHIVE_CHANNEL_IDS": "channel-1",
        "FEEDHIVE_WORKSPACE_ID": "ws-2",
    }
    payload_drafts = [
        {**draft.model_dump(), "handoff_text": draft.handoff_text, "handoff_link": draft.handoff_link}
        for draft in drafts
    ]
    for scheduler in ("buffer", "publer", "feedhive"):
        adapter = SchedulerAdapter.from_env(scheduler, environ=env)
        path = write_payload_document(
            adapter, payload_drafts, tmp_path / f"posts.{scheduler}_payloads.json"
        )
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["scheduler"] == scheduler
        assert len(document["payloads"]) == 2
        assert "key" not in json.dumps(document["payloads"])


@pytest.mark.asyncio
async def test_stale_element_recovers_after_dom_rerender(
    fixture_site: str, tmp_path: Path
) -> None:
    driver = BrowserDriver(headless=True, allowed_domains=["127.0.0.1"], no_sandbox=True)
    await driver.start()
    rerender_count = 0

    async def interlock(action: str, decision: AgentStepDecision, observation: Observation) -> bool:
        nonlocal rerender_count
        if action == "click" and rerender_count == 0:
            rerender_count += 1
            await driver.page.evaluate("window.rerenderButton()")
            # Give the stale stamped id time to disappear from the DOM.
            await driver.page.wait_for_timeout(50)
        return True

    try:
        perception = Perception(driver, tmp_path / "run", max_elements=100, draw_som=True)
        executor = AgentExecutor(
            driver,
            perception,
            _SingleClickBrain(),
            allowed_domains=["127.0.0.1"],
            max_steps=4,
            timeout_sec=20.0,
            interlock=interlock,
            action_settle_sec=0.05,
            wait_sec=0.05,
            action_timeout_ms=400,
        )
        result = await executor.run(
            "Click Run action and confirm the status changes.",
            f"{fixture_site}/stale.html",
        )
    finally:
        await driver.close()

    assert result.status == "completed", result.error
    assert result.steps[0].result_ok is True
    assert "recovered stale element" in result.steps[0].result_message
    assert rerender_count == 1


class _SingleClickBrain:
    last_usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "cost_usd": 0.0}

    def build_system_prompt(
        self,
        goal: str,
        observation: Observation,
        history: Sequence[dict[str, Any]] = (),
        *,
        is_final_step: bool = False,
    ) -> str:
        return goal

    async def decide(
        self,
        goal: str,
        observation: Observation,
        history: Sequence[dict[str, Any]] = (),
        *,
        is_final_step: bool = False,
    ) -> AgentStepDecision:
        if not history:
            button = next(el for el in observation.elements if el.text == "Run action")
            return AgentStepDecision(
                thought="Click the action button", action="click", element_id=button.id
            )
        return AgentStepDecision(
            thought="Status is done", action="done", final_answer="status=done"
        )
