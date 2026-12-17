from __future__ import annotations

import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import pytest

from src.driver import BrowserDriver
from src.executor import AgentExecutor, run_agent_loop
from src.logger import TrajectoryLogger
from src.perception import Observation, Perception
from src.schemas import AgentStepDecision

PAGE_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Agent smoke page</title></head>
<body>
  <h1>Agent smoke page</h1>
  <button id="btn" onclick="this.textContent='Clicked (1)'; document.getElementById('status').textContent='clicked';">Click me</button>
  <a href="/docs.html">Docs link</a>
  <input id="search" placeholder="Search" aria-label="Search box">
  <p id="status">idle</p>
  <button style="display:none">Hidden button</button>
  <button style="position:absolute; top:3000px">Far away button</button>
</body>
</html>
"""


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


@pytest.fixture
def local_site(tmp_path: Path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text(PAGE_HTML, encoding="utf-8")
    (site / "docs.html").write_text("<html><body><h1>Docs</h1></body></html>", encoding="utf-8")
    handler = partial(_QuietHandler, directory=str(site))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/index.html"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


class _ClickThenDoneBrain:
    """No-network decision source for the real-browser smoke test."""

    def __init__(self) -> None:
        self.final_flags: list[bool] = []
        self.calls = 0
        self.last_usage = {
            "input_tokens": 21,
            "output_tokens": 9,
            "total_tokens": 30,
            "cost_usd": 0.0,
        }

    def build_system_prompt(
        self,
        goal: str,
        observation: Observation,
        history: Sequence[dict[str, Any]] = (),
        *,
        is_final_step: bool = False,
    ) -> str:
        self.final_flags.append(is_final_step)
        return f"goal={goal}; url={observation.url}; history={len(history)}; final={is_final_step}"

    async def decide(
        self,
        goal: str,
        observation: Observation,
        history: Sequence[dict[str, Any]] = (),
        *,
        is_final_step: bool = False,
    ) -> AgentStepDecision:
        self.calls += 1
        if not history:
            button = next(
                element
                for element in observation.elements
                if element.tag == "button" and element.text == "Click me"
            )
            return AgentStepDecision(
                thought="Click the counter button.",
                action="click",
                element_id=button.id,
            )
        assert history[0]["action"] == "click"
        assert history[0]["result_ok"] is True
        return AgentStepDecision(
            thought="The click changed the button label; finish.",
            action="done",
            final_answer="clicked",
        )


@pytest.mark.asyncio
async def test_real_browser_click_flow_with_dom_indexer_som_and_logger(
    local_site: str, tmp_path: Path
) -> None:
    driver = BrowserDriver(
        headless=True,
        allowed_domains=["127.0.0.1"],
        no_sandbox=True,
    )
    await driver.start()

    try:
        logger = TrajectoryLogger(tmp_path / "trajectory.jsonl", session_id="browser-smoke")
        perception = Perception(driver, tmp_path / "run", max_elements=150, draw_som=True)
        brain = _ClickThenDoneBrain()
        executor = AgentExecutor(
            driver,
            perception,
            brain,
            logger=logger,
            allowed_domains=["127.0.0.1"],
            max_steps=5,
            timeout_sec=30.0,
            action_settle_sec=0.05,
            wait_sec=0.05,
        )

        result = await executor.run("Click the button and confirm the status changes.", local_site)

        assert result.status == "completed", result.error
        assert result.final_answer == "clicked"
        assert [record.action for record in result.steps] == ["click", "done"]
        assert all(record.result_ok for record in result.steps)
        assert brain.final_flags == [False, False]
        assert result.input_tokens == 42
        assert result.output_tokens == 18
        assert result.total_tokens == 60
        assert await driver.page.inner_text("#status") == "clicked"
        assert await driver.page.inner_text("#btn") == "Clicked (1)"

        records = logger.read_records()
        assert len(records) == 2
        first = records[0]
        assert first["url"] == local_site
        assert first["viewport_resolution"] == "1280x800"
        assert first["execution_result"]["ok"] is True
        assert first["chosen_action"]["action"] == "click"
        assert first["prompt_context"]["is_final_step"] is False
        assert first["thought"] == "Click the counter button."
        assert first["usage"]["total_tokens"] == 30

        dom = first["dom_snapshot"]
        texts = {item["text"] for item in dom}
        placeholders = {item["placeholder"] for item in dom}
        assert "Click me" in texts
        assert "Docs link" in texts
        assert "Hidden button" not in texts
        assert "Far away button" not in texts
        assert "Search" in placeholders
        assert [item["id"] for item in dom] == list(range(1, len(dom) + 1))

        raw_path = Path(first["screenshot_paths"]["raw"])
        som_path = Path(first["screenshot_paths"]["som"])
        assert raw_path.is_file()
        assert som_path.is_file()
        assert som_path.name == "step_0001_som.png"
        assert second_records_ok(records[1], local_site)
    finally:
        await driver.close()


def second_records_ok(record: dict[str, Any], local_site: str) -> bool:
    return (
        record["step"] == 2
        and record["chosen_action"]["action"] == "done"
        and record["final_answer"] == "clicked"
        and record["url"] == local_site
        and record["execution_result"]["ok"] is True
    )


@pytest.mark.asyncio
async def test_run_agent_loop_creates_and_closes_its_own_session(
    local_site: str, tmp_path: Path
) -> None:
    result = await run_agent_loop(
        goal="Click the button and confirm the status changes.",
        start_url=local_site,
        allowed_domains=["127.0.0.1"],
        max_steps=5,
        timeout_sec=30.0,
        output_dir=tmp_path / "runs",
        session_id="e2e-smoke",
        brain=_ClickThenDoneBrain(),
        include_screenshot=True,
        headless=True,
        no_sandbox=True,
    )

    assert result.status == "completed", result.error
    assert result.session_id == "e2e-smoke"
    assert result.final_answer == "clicked"
    assert [record.action for record in result.steps] == ["click", "done"]
    assert result.trajectory_path == str(tmp_path / "runs" / "e2e-smoke" / "trajectory.jsonl")
    trajectory = Path(result.trajectory_path)
    assert trajectory.is_file()
    assert len(trajectory.read_text(encoding="utf-8").splitlines()) == 2
    som = tmp_path / "runs" / "e2e-smoke" / "screenshots" / "step_0001_som.png"
    assert som.is_file()
