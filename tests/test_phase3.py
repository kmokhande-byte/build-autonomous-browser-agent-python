from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from src.executor import AgentExecutor
from src.logger import TrajectoryLogger
from src.memory import ResearchMemory, normalize_url
from src.schemas import AgentStepDecision
from src.sessions import DomainRateLimiter, SessionManager, SessionSpec
from tests.support import FakeDriver, FakePerception, ScriptedBrain, make_observation


def _executor(
    driver: FakeDriver,
    brain: ScriptedBrain,
    *,
    logger: TrajectoryLogger,
    max_steps: int = 5,
) -> AgentExecutor:
    return AgentExecutor(
        driver,
        FakePerception([make_observation()]),
        brain,
        logger=logger,
        allowed_domains=["example.com"],
        max_steps=max_steps,
        timeout_sec=5.0,
        action_settle_sec=0.0,
        wait_sec=0.0,
    )


@pytest.mark.asyncio
async def test_resume_continues_without_repeating_completed_actions(tmp_path: Path) -> None:
    logger = TrajectoryLogger(tmp_path / "trajectory.jsonl", session_id="sess-1")
    await logger.log_step(
        step=1,
        url="https://example.com/a",
        chosen_action={"action": "navigate", "target_url": "https://example.com/a"},
        execution_result={"ok": True, "message": "Navigated to https://example.com/a"},
        usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cost_usd": 0.01},
    )
    await logger.log_step(
        step=2,
        url="https://example.com/b",
        chosen_action={"action": "navigate", "target_url": "https://example.com/b"},
        execution_result={"ok": True, "message": "Navigated to https://example.com/b"},
        usage={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30, "cost_usd": 0.02},
    )
    # A truncated trailing line from a crash must be ignored on resume.
    with logger.path.open("a", encoding="utf-8") as handle:
        handle.write('{"step": 3, "url": "https://exa')

    driver = FakeDriver(["example.com"])
    brain = ScriptedBrain(
        [
            AgentStepDecision(
                thought="retry a", action="navigate", url="https://example.com/a"
            ),
            AgentStepDecision(
                thought="go to c", action="navigate", url="https://example.com/c"
            ),
            AgentStepDecision(thought="done", action="done", final_answer="resumed ok"),
        ]
    )
    executor = _executor(driver, brain, logger=logger, max_steps=7)
    executor.perception = FakePerception(
        [
            make_observation(url="https://example.com/b"),
            make_observation(url="https://example.com/c"),
            make_observation(url="https://example.com/d"),
            make_observation(url="https://example.com/e"),
        ]
    )

    result = await executor.run("goal", "https://example.com/", resume=True)

    assert result.status == "completed"
    assert result.final_answer == "resumed ok"
    assert result.resumed_from_step == 2
    # Navigated from the last recorded URL, not start_url.
    assert driver.goto_calls == ["https://example.com/b", "https://example.com/c"]
    assert [step.step for step in result.steps] == [1, 2, 3, 4, 5]
    assert result.steps[2].action == "navigate"
    assert result.steps[2].target_url == "https://example.com/a"
    assert "already completed in an earlier session" in result.steps[2].result_message
    recorded = logger.read_records(strict=False)
    assert "skipped_completed_action" in recorded[2]["guardrails"]
    assert result.steps[3].target_url == "https://example.com/c"
    assert result.total_tokens == 30 + 3 * int(brain.usage["total_tokens"])
    # Resumed model call received the prior history.
    assert len(brain.calls[0]["history"]) == 2


@pytest.mark.asyncio
async def test_resume_after_completed_run_returns_immediately(tmp_path: Path) -> None:
    logger = TrajectoryLogger(tmp_path / "trajectory.jsonl", session_id="sess-2")
    await logger.log_step(
        step=1,
        url="https://example.com/",
        chosen_action={"action": "done", "final_answer": "already finished"},
        execution_result={"ok": True, "message": "Done"},
        final_answer="already finished",
        usage={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5, "cost_usd": 0.0},
    )
    driver = FakeDriver(["example.com"])
    brain = ScriptedBrain([], final_answer="should not run")
    executor = _executor(driver, brain, logger=logger)

    result = await executor.run("goal", "https://example.com/", resume=True)

    assert result.status == "completed"
    assert result.final_answer == "already finished"
    assert driver.goto_calls == []
    assert brain.calls == []


def test_memory_dedupes_and_persists(tmp_path: Path) -> None:
    path = tmp_path / "memory.json"
    memory = ResearchMemory(path)

    assert normalize_url("HTTPS://Example.com/path/#frag") == "https://example.com/path"
    assert memory.remember_url("https://example.com/a#top", "A") is True
    assert memory.remember_url("https://example.com/a", "A again") is False
    assert memory.has_url("https://example.com/a")

    assert memory.remember_note("Key point", "https://example.com/a") is True
    assert memory.remember_note("  key   point ", "https://example.com/a") is False

    drafts = [
        {"title": "First", "discussion_url": "https://example.com/1"},
        {"title": "Second", "url": "https://example.com/2"},
    ]
    assert memory.filter_new_drafts(drafts) == drafts
    assert memory.remember_drafts(drafts) == 2
    assert memory.remember_drafts(drafts) == 0
    assert memory.filter_new_drafts(drafts) == []

    reloaded = ResearchMemory(path)
    assert reloaded.has_draft({"title": "First", "handoff_link": "https://example.com/1/#x"})
    assert "First" in reloaded.context()


def test_memory_filter_dedupes_within_batch(tmp_path: Path) -> None:
    memory = ResearchMemory(tmp_path / "memory.json")
    drafts = [
        {"title": "Same", "discussion_url": "https://example.com/item"},
        {"title": "Same", "discussion_url": "https://example.com/item"},
    ]
    assert len(memory.filter_new_drafts(drafts)) == 1


@pytest.mark.asyncio
async def test_domain_rate_limiter_spaces_and_isolates_domains() -> None:
    now = 100.0
    sleeps: list[float] = []

    def clock() -> float:
        return now

    async def fake_sleep(delay: float) -> None:
        nonlocal now
        sleeps.append(round(delay, 6))
        now += delay

    limiter = DomainRateLimiter(
        min_interval_sec=0.5,
        max_concurrent_per_domain=1,
        clock=clock,
        sleep=fake_sleep,
    )
    assert await limiter.reserve("https://a.example.com/1") == 0.0
    assert await limiter.reserve("https://a.example.com/2") == pytest.approx(0.5)
    assert await limiter.reserve("https://b.example.com/1") == 0.0
    assert sleeps == [0.5]


@pytest.mark.asyncio
async def test_rate_limiter_caps_per_domain_concurrency() -> None:
    limiter = DomainRateLimiter(min_interval_sec=0.0, max_concurrent_per_domain=1)
    active = 0
    peak = 0

    async def task() -> None:
        nonlocal active, peak
        async with limiter.limit("https://same.example.com/page"):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1

    await asyncio.gather(task(), task(), task())
    assert peak == 1


@pytest.mark.asyncio
async def test_session_manager_bounds_concurrency_and_isolates_failures() -> None:
    manager = SessionManager(max_concurrency=2)
    active = 0
    peak = 0

    async def runner(spec: SessionSpec) -> Any:
        nonlocal active, peak
        if spec.session_id == "bad":
            raise RuntimeError("boom")
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03)
        active -= 1
        return spec.session_id

    specs = [
        SessionSpec(session_id=f"s{i}", goal="g", start_url="https://example.com/")
        for i in range(4)
    ] + [SessionSpec(session_id="bad", goal="g", start_url="https://example.com/")]

    outcomes = await manager.run_all(specs, runner=runner)

    assert peak == 2
    assert set(outcomes) == {"s0", "s1", "s2", "s3", "bad"}
    assert outcomes["bad"].ok is False
    assert "boom" in (outcomes["bad"].error or "")
    assert all(outcomes[f"s{i}"].ok for i in range(4))

    with pytest.raises(ValueError, match="unique"):
        await manager.run_all([specs[0], specs[0]], runner=runner)


class _DoneBrain:
    last_usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "cost_usd": 0.0}

    def build_system_prompt(
        self,
        goal: str,
        observation: Any,
        history: Sequence[dict[str, Any]] = (),
        *,
        is_final_step: bool = False,
    ) -> str:
        return goal

    async def decide(
        self,
        goal: str,
        observation: Any,
        history: Sequence[dict[str, Any]] = (),
        *,
        is_final_step: bool = False,
    ) -> AgentStepDecision:
        return AgentStepDecision(thought="done", action="done", final_answer="ok")


@pytest.mark.asyncio
async def test_session_manager_runs_concurrent_browser_sessions(tmp_path: Path) -> None:
    import threading
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    site = Path(__file__).resolve().parent / "fixtures" / "site"

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(QuietHandler, directory=str(site))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        manager = SessionManager(
            max_concurrency=2,
            rate_limiter=DomainRateLimiter(
                min_interval_sec=0.05, max_concurrent_per_domain=1
            ),
            brain_factory=lambda spec: _DoneBrain(),
            output_dir=tmp_path / "runs",
            headless=True,
            no_sandbox=True,
            include_screenshot=False,
        )
        specs = [
            SessionSpec(
                session_id=f"sess-{i}",
                goal="Finish",
                start_url=f"{base_url}/index.html",
                allowed_domains=["127.0.0.1"],
                max_steps=3,
                timeout_sec=20.0,
            )
            for i in range(2)
        ]
        outcomes = await manager.run_all(specs)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

    for i in range(2):
        outcome = outcomes[f"sess-{i}"]
        assert outcome.ok is True, outcome.error
        assert outcome.result is not None
        assert outcome.result.status == "completed"
        assert Path(outcome.result.trajectory_path or "").is_file()
        records = [
            json.loads(line)
            for line in Path(outcome.result.trajectory_path or "").read_text().splitlines()
            if line.strip()
        ]
        assert records[0]["step"] == 1
