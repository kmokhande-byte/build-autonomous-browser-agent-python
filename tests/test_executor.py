from __future__ import annotations

import time

import pytest

from src.executor import AgentExecutor
from src.logger import TrajectoryLogger
from src.schemas import AgentStepDecision
from tests.support import FakeDriver, FakePerception, ScriptedBrain, make_observation


def _executor(
    driver: FakeDriver,
    perception: FakePerception,
    brain: ScriptedBrain,
    *,
    allowed_domains=("example.com",),
    max_steps: int = 5,
    timeout_sec: float = 5.0,
    interlock=None,
    logger=None,
) -> AgentExecutor:
    return AgentExecutor(
        driver,
        perception,
        brain,
        logger=logger,
        allowed_domains=list(allowed_domains),
        max_steps=max_steps,
        timeout_sec=timeout_sec,
        interlock=interlock,
        action_settle_sec=0.0,
        wait_sec=0.0,
    )


@pytest.mark.asyncio
async def test_domain_allowlist_blocks_navigate_action() -> None:
    driver = FakeDriver(["example.com"])
    observation = make_observation()
    brain = ScriptedBrain(
        [AgentStepDecision(thought="visit evil", action="navigate", url="https://evil.example.net/")],
        final_answer="stopped safely",
    )
    executor = _executor(
        driver,
        FakePerception([observation]),
        brain,
        max_steps=3,  # step 1 normal, step 2 forced extraction
    )
    result = await executor.run("go anywhere", "https://example.com/")

    assert result.status == "completed"
    assert result.final_answer == "stopped safely"
    assert driver.goto_calls == ["https://example.com/"]
    first = result.steps[0]
    assert first.action == "navigate"
    assert first.target_url == "https://evil.example.net/"
    assert first.result_ok is False
    assert "Domain allowlist blocked navigate" in first.result_message
    assert [call["is_final_step"] for call in brain.calls] == [False, True]
    assert result.steps[-1].action == "done"


@pytest.mark.asyncio
async def test_initial_url_outside_allowlist_fails_before_navigation() -> None:
    driver = FakeDriver(["example.com"])
    brain = ScriptedBrain([], final_answer="never")
    executor = _executor(driver, FakePerception([make_observation()]), brain)
    result = await executor.run("goal", "https://not-allowed.example.org/")
    assert result.status == "error"
    assert "DomainNotAllowedError" in (result.error or "")
    assert driver.goto_calls == []
    assert brain.calls == []


@pytest.mark.asyncio
async def test_loop_detection_forces_extraction_and_logs_guardrail(tmp_path) -> None:
    driver = FakeDriver(["example.com"])
    observation = make_observation(texts=("Home", "About"))
    brain = ScriptedBrain(
        [AgentStepDecision(thought="wait once", action="wait")],
        final_answer="extracted after loop",
    )
    logger = TrajectoryLogger(tmp_path / "trajectory.jsonl", session_id="loop-session")
    executor = _executor(
        driver,
        FakePerception([observation]),  # same URL + same top elements every step
        brain,
        max_steps=10,
        logger=logger,
    )
    result = await executor.run("goal", "https://example.com/")

    assert result.status == "completed"
    assert result.final_answer == "extracted after loop"
    assert len(result.steps) == 2
    assert [call["is_final_step"] for call in brain.calls] == [False, True]
    assert result.steps[1].action == "done"
    # Two model calls: 10/5/15 tokens and 0.01 cost each.
    assert result.input_tokens == 20
    assert result.output_tokens == 10
    assert result.total_tokens == 30
    assert result.cost_usd == pytest.approx(0.02)
    assert result.session_id == "loop-session"
    assert result.trajectory_path == str(logger.path)

    records = logger.read_records()
    assert len(records) == 2
    assert "loop_detected" in records[1]["guardrails"]
    assert "forced_extraction_on_loop" in records[1]["guardrails"]
    assert records[1]["final_answer"] == "extracted after loop"


@pytest.mark.asyncio
async def test_step_budget_forces_extraction_at_max_steps_minus_one() -> None:
    driver = FakeDriver(["example.com"])
    observations = [
        make_observation(texts=("Home",)),
        make_observation(texts=("Home", "Page 2")),
        make_observation(texts=("Home", "Page 2", "Page 3")),
        make_observation(texts=("Home", "Page 2", "Page 3", "Page 4")),
    ]
    brain = ScriptedBrain(
        [AgentStepDecision(thought="wait", action="wait")],
        final_answer="budget respected",
    )
    executor = _executor(
        driver,
        FakePerception(observations),
        brain,
        max_steps=5,  # forces extraction on step 4, never step 5
    )
    result = await executor.run("goal", "https://example.com/")

    assert result.status == "completed"
    assert len(result.steps) == 4
    assert [call["is_final_step"] for call in brain.calls] == [False, False, False, True]
    assert result.steps[-1].action == "done"
    assert result.final_answer == "budget respected"
    assert result.input_tokens == 40
    assert result.total_tokens == 60


@pytest.mark.asyncio
async def test_human_interlock_blocks_state_mutating_click() -> None:
    driver = FakeDriver(["example.com"])
    observation = make_observation(texts=("Launch rocket",), tags=("button",))
    calls: list[tuple[str, int | None]] = []

    def deny(action: str, decision: AgentStepDecision, _observation) -> bool:
        calls.append((action, decision.element_id))
        return False

    brain = ScriptedBrain(
        [AgentStepDecision(thought="click it", action="click", element_id=1)],
        final_answer="not clicked",
    )
    executor = _executor(
        driver,
        FakePerception([observation]),
        brain,
        max_steps=3,
        interlock=deny,
    )
    result = await executor.run("click the button", "https://example.com/")

    assert calls == [("click", 1)]
    assert result.status == "completed"
    first = result.steps[0]
    assert first.action == "click"
    assert first.result_ok is False
    assert "human-in-the-loop interlock" in first.result_message
    # The fake page has no locator/click; reaching it would have raised instead.
    assert result.final_answer == "not clicked"


@pytest.mark.asyncio
async def test_async_human_interlock_is_awaited() -> None:
    driver = FakeDriver(["example.com"])
    observation = make_observation(texts=("Type here",), tags=("input",))

    async def allow(action: str, decision: AgentStepDecision, _observation) -> bool:
        assert action == "type_text"
        assert decision.text == "hello"
        return False  # deny so the fake page is never touched

    brain = ScriptedBrain(
        [AgentStepDecision(thought="type", action="type_text", element_id=1, text="hello")],
        final_answer="done",
    )
    executor = _executor(
        driver, FakePerception([observation]), brain, max_steps=3, interlock=allow
    )
    result = await executor.run("type hello", "https://example.com/")
    assert result.steps[0].result_ok is False
    assert "interlock" in result.steps[0].result_message


@pytest.mark.asyncio
async def test_global_timeout_stops_a_slow_model_call() -> None:
    driver = FakeDriver(["example.com"])
    brain = ScriptedBrain([], delay_sec=0.5)
    executor = _executor(
        driver,
        FakePerception([make_observation()]),
        brain,
        max_steps=5,
        timeout_sec=0.05,
    )
    started = time.monotonic()
    result = await executor.run("slow goal", "https://example.com/")
    elapsed = time.monotonic() - started
    assert result.status == "timeout"
    assert "Global timeout" in (result.error or "")
    assert elapsed < 0.4
    assert result.steps == []
