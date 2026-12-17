"""Small in-memory doubles for executor tests (no browser or model needed)."""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

from src.driver import validate_url
from src.perception import Observation
from src.schemas import AgentStepDecision, DomElement, ElementBBox


def make_observation(
    *,
    url: str = "https://example.com/",
    texts: Sequence[str] = ("Home", "About"),
    tags: Sequence[str] | None = None,
) -> Observation:
    tags = list(tags or ["a"] * len(texts))
    elements = [
        DomElement(
            id=index,
            tag=tags[index - 1],
            text=text,
            bbox=ElementBBox(x=10, y=10 + index * 30, width=120, height=24),
        )
        for index, text in enumerate(texts, start=1)
    ]
    return Observation(
        url=url,
        title="Example",
        elements=elements,
        viewport_width=1280,
        viewport_height=800,
    )


class FakePage:
    """Marker page; action tests using it are limited to interlock denials."""

    url = "https://example.com/"


class FakeDriver:
    def __init__(self, allowed_domains: Sequence[str] = ("example.com",)) -> None:
        self.allowed_domains = list(allowed_domains)
        self._url = ""
        self.goto_calls: list[str] = []
        self.page = FakePage()

    @property
    def current_url(self) -> str:
        return self._url

    async def goto(self, url: str, *, allowed_domains: Sequence[str] | None = None, **_kwargs: Any) -> str:
        domains = self.allowed_domains if allowed_domains is None else list(allowed_domains)
        validate_url(url, domains)
        self.goto_calls.append(url)
        self._url = url
        self.page.url = url
        return url


class FakePerception:
    def __init__(
        self,
        observations: Sequence[Observation],
        refreshed: Sequence[DomElement] | None = None,
    ) -> None:
        self.observations = list(observations)
        self.refreshed = list(refreshed or [])
        self.calls = 0
        self.refresh_calls = 0

    async def observe(self, step: int = 0) -> Observation:
        index = min(self.calls, len(self.observations) - 1)
        self.calls += 1
        return self.observations[index]

    async def refresh_elements(self) -> list[DomElement]:
        self.refresh_calls += 1
        return list(self.refreshed)


class ScriptedBrain:
    """Returns scripted non-final actions and a cooperative done on forced steps."""

    def __init__(
        self,
        responses: Sequence[AgentStepDecision],
        *,
        final_answer: str = "final answer",
        usage: dict[str, float] | None = None,
        delay_sec: float = 0.0,
    ) -> None:
        self.responses = list(responses)
        self.final_answer = final_answer
        self.usage = usage or {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "cost_usd": 0.01,
        }
        self.delay_sec = delay_sec
        self.last_usage: dict[str, float] = {}
        self.calls: list[dict[str, Any]] = []
        self.prompts: list[str] = []

    def build_system_prompt(
        self,
        goal: str,
        observation: Observation,
        history: Sequence[dict[str, Any]] = (),
        *,
        is_final_step: bool = False,
    ) -> str:
        prompt = f"goal={goal};url={observation.url};history={len(history)};final={is_final_step}"
        self.prompts.append(prompt)
        return prompt

    async def decide(
        self,
        goal: str,
        observation: Observation,
        history: Sequence[dict[str, Any]] = (),
        *,
        is_final_step: bool = False,
    ) -> AgentStepDecision:
        call_index = len(self.calls)
        self.calls.append(
            {
                "goal": goal,
                "observation": observation,
                "history": list(history),
                "is_final_step": is_final_step,
            }
        )
        self.last_usage = dict(self.usage)
        if self.delay_sec:
            await asyncio.sleep(self.delay_sec)
        if is_final_step:
            return AgentStepDecision(
                thought="Final extraction is required.",
                action="done",
                final_answer=self.final_answer,
            )
        if not self.responses:
            return AgentStepDecision(thought="Nothing left to do.", action="done", final_answer=self.final_answer)
        index = min(call_index, len(self.responses) - 1)
        return self.responses[index]
