"""Action execution, guardrails, forced extraction, and the agent run loop."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import math
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Sequence
from urllib.parse import urljoin, urlparse

from pydantic import BaseModel, Field

from .brain import Brain, BrainConfig, BrainError, parse_decision
from .driver import (
    BrowserDriver,
    DomainNotAllowedError,
    is_domain_allowed,
    validate_url,
)
from .logger import TrajectoryLogger
from .perception import Observation, Perception
from .schemas import AgentStepDecision, AgentStepRecord, DomElement

HumanInterlock = Callable[
    [str, AgentStepDecision, Observation],
    bool | Awaitable[bool],
]
RunStatus = Literal["completed", "timeout", "error", "step_budget_exhausted"]

STATE_MUTATING_ACTIONS = frozenset({"click", "type_text"})
DEFAULT_MAX_STEPS = 20
DEFAULT_TIMEOUT_SEC = 180.0
DEFAULT_SCROLL_PIXELS = 700
DEFAULT_ACTION_SETTLE_SEC = 0.35
DEFAULT_WAIT_SEC = 1.0


class AgentRunResult(BaseModel):
    """Structured result returned by AgentExecutor.run and run_agent_loop."""

    status: RunStatus
    final_answer: str | None = None
    steps: list[AgentStepRecord] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    duration_sec: float = 0.0
    session_id: str | None = None
    trajectory_path: str | None = None
    error: str | None = None
    resumed_from_step: int = 0

    @property
    def success(self) -> bool:
        return self.status == "completed"


def loop_fingerprint(elements: Sequence[DomElement], limit: int = 20) -> str:
    """SHA-256 of the top elements' visible text and labels."""

    lines = [
        f"{element.tag}|{element.text[:80]}|{element.aria_label or ''}|"
        f"{element.placeholder or ''}"
        for element in elements[:limit]
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def loop_key(url: str, elements: Sequence[DomElement], limit: int = 20) -> str:
    """SHA-256 over (current_url, top_elements_text_fingerprint)."""

    fingerprint = loop_fingerprint(elements, limit=limit)
    return hashlib.sha256(f"{url}\x1f{fingerprint}".encode("utf-8")).hexdigest()


class AgentExecutor:
    """Run the perceive -> decide -> act -> log loop with hard guardrails."""

    def __init__(
        self,
        driver: BrowserDriver,
        perception: Perception,
        brain: Brain,
        *,
        logger: TrajectoryLogger | None = None,
        allowed_domains: Sequence[str] | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        interlock: HumanInterlock | None = None,
        scroll_pixels: int = DEFAULT_SCROLL_PIXELS,
        action_settle_sec: float = DEFAULT_ACTION_SETTLE_SEC,
        wait_sec: float = DEFAULT_WAIT_SEC,
        action_timeout_ms: int = 10_000,
    ) -> None:
        if max_steps < 2:
            raise ValueError("max_steps must be at least 2 so forced extraction has a step")
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")
        self.driver = driver
        self.perception = perception
        self.brain = brain
        self.logger = logger
        self.allowed_domains = list(
            driver.allowed_domains if allowed_domains is None else allowed_domains
        )
        self.max_steps = int(max_steps)
        self.timeout_sec = float(timeout_sec)
        self.interlock = interlock
        self.scroll_pixels = int(scroll_pixels)
        self.action_settle_sec = float(action_settle_sec)
        self.wait_sec = float(wait_sec)
        self.action_timeout_ms = int(action_timeout_ms)
        self._started_at = 0.0

    # ------------------------------------------------------------------ helpers
    def _elapsed(self) -> float:
        return time.monotonic() - self._started_at

    def _remaining(self) -> float:
        return self.timeout_sec - self._elapsed()

    def _selector(self, element_id: int) -> str:
        return f'[data-agent-id="{int(element_id)}"]'

    @staticmethod
    def _decision_payload(decision: AgentStepDecision) -> dict[str, Any]:
        return {
            "action": decision.action,
            "element_id": decision.element_id,
            "text": decision.text,
            "scroll_direction": decision.scroll_direction,
            "url": decision.url,
            "final_answer": decision.final_answer,
        }

    async def _passes_interlock(
        self, action: str, decision: AgentStepDecision, observation: Observation
    ) -> bool:
        if self.interlock is None:
            return True
        outcome = self.interlock(action, decision, observation)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        return bool(outcome)

    @staticmethod
    def _new_record(
        *,
        step: int,
        observation: Observation,
        decision: AgentStepDecision,
        ok: bool,
        message: str,
    ) -> AgentStepRecord:
        return AgentStepRecord(
            step=step,
            url=observation.url,
            thought=decision.thought,
            action=decision.action,
            element_id=decision.element_id,
            text=decision.text,
            scroll_direction=decision.scroll_direction,
            target_url=decision.url,
            result_ok=ok,
            result_message=message,
            final_answer=decision.final_answer,
        )

    # ------------------------------------------------------------------ actions
    async def _execute_action(
        self,
        decision: AgentStepDecision,
        observation: Observation,
    ) -> tuple[bool, str]:
        """Execute one validated decision. Returns (ok, message)."""

        action = decision.action
        page = self.driver.page

        if action == "done":
            return True, "Final answer produced"

        if action in STATE_MUTATING_ACTIONS:
            if not await self._passes_interlock(action, decision, observation):
                return False, f"Blocked by human-in-the-loop interlock before {action}"

        try:
            if action == "click":
                if decision.element_id is None:
                    return False, "click requires element_id"
                return await self._run_with_stale_recovery(
                    observation,
                    decision.element_id,
                    "click",
                    lambda element_id: self._click_element(page, observation, element_id),
                )

            if action == "type_text":
                if decision.element_id is None or decision.text is None:
                    return False, "type_text requires element_id and text"
                text_value = decision.text
                return await self._run_with_stale_recovery(
                    observation,
                    decision.element_id,
                    "type_text",
                    lambda element_id: self._type_element(page, element_id, text_value),
                )

            if action == "scroll":
                direction = decision.scroll_direction or "down"
                delta = self.scroll_pixels if direction == "down" else -self.scroll_pixels
                await page.mouse.wheel(0, delta)
                await self._settle()
                return True, f"Scrolled {direction} by {abs(delta)} pixels"

            if action == "navigate":
                target_url = decision.url or ""
                validate_url(target_url, self.allowed_domains)
                final_url = await self.driver.goto(target_url, allowed_domains=self.allowed_domains)
                return True, f"Navigated to {final_url}"

            if action == "wait":
                await asyncio.sleep(min(self.wait_sec, max(0.0, self._remaining())))
                await self._settle()
                return True, f"Waited {self.wait_sec:.1f}s"

            return False, f"Unsupported action: {action}"
        except DomainNotAllowedError as exc:
            return False, f"Domain allowlist blocked navigate: {exc}"
        except ValueError as exc:
            return False, f"Invalid navigate URL: {exc}"
        except Exception as exc:  # Playwright and page errors are recoverable step failures.
            text = str(exc).replace("\n", " ")[:300]
            return False, f"{action} failed: {type(exc).__name__}: {text}"

    async def _click_element(
        self, page: Any, observation: Observation, element_id: int
    ) -> tuple[bool, str]:
        locator = page.locator(self._selector(element_id)).first
        href = await locator.get_attribute("href", timeout=self.action_timeout_ms)
        if href:
            target = urljoin(observation.url, href)
            if not is_domain_allowed(target, self.allowed_domains):
                return (
                    False,
                    f"Blocked click: target {urlparse(target).hostname!r} is not "
                    "in the domain allowlist",
                )
        await locator.click(timeout=self.action_timeout_ms)
        await self._settle()
        if not is_domain_allowed(self.driver.current_url, self.allowed_domains):
            blocked_host = urlparse(self.driver.current_url).hostname
            try:
                await page.go_back(wait_until="domcontentloaded", timeout=5_000)
            except Exception:
                pass
            return (
                False,
                f"Blocked navigation after click: {blocked_host!r} is not in the "
                "domain allowlist",
            )
        return True, f"Clicked element {element_id}"

    async def _type_element(
        self, page: Any, element_id: int, text: str
    ) -> tuple[bool, str]:
        locator = page.locator(self._selector(element_id)).first
        tag = await locator.evaluate(
            "el => el.tagName.toLowerCase()", timeout=self.action_timeout_ms
        )
        if tag == "select":
            await locator.select_option(label=text, timeout=self.action_timeout_ms)
        else:
            await locator.fill(text, timeout=self.action_timeout_ms)
        await self._settle()
        return True, f"Typed {len(text)} characters into element {element_id}"

    async def _run_with_stale_recovery(
        self,
        observation: Observation,
        element_id: int,
        action: str,
        operation: Callable[[int], Awaitable[tuple[bool, str]]],
    ) -> tuple[bool, str]:
        try:
            return await operation(element_id)
        except Exception as first_error:
            replacement = await self._recover_stale_element_id(observation, element_id)
            if replacement is None:
                raise first_error
            ok, message = await operation(replacement)
            if ok:
                message = (
                    f"{message} (recovered stale element {element_id} -> {replacement})"
                )
            return ok, message

    async def _recover_stale_element_id(
        self, observation: Observation, element_id: int
    ) -> int | None:
        original = next(
            (element for element in observation.elements if element.id == element_id),
            None,
        )
        if original is None:
            return None
        try:
            fresh = await self.perception.refresh_elements()
        except Exception:
            return None
        match = self._match_replacement(original, fresh)
        return match.id if match is not None else None

    @staticmethod
    def _match_replacement(
        original: DomElement, elements: Sequence[DomElement]
    ) -> DomElement | None:
        candidates = [element for element in elements if element.tag == original.tag]
        if not candidates:
            return None

        def center(element: DomElement) -> tuple[float, float]:
            return (
                element.bbox.x + element.bbox.width / 2,
                element.bbox.y + element.bbox.height / 2,
            )

        def identifier_score(candidate: DomElement) -> int:
            score = 0
            for field in ("text", "aria_label", "placeholder"):
                expected = (getattr(original, field) or "").strip().lower()
                actual = (getattr(candidate, field) or "").strip().lower()
                if expected and actual == expected:
                    score += 1
            return score

        ox, oy = center(original)
        ranked = sorted(
            candidates,
            key=lambda candidate: (
                -identifier_score(candidate),
                math.hypot(center(candidate)[0] - ox, center(candidate)[1] - oy),
            ),
        )
        best = ranked[0]
        if identifier_score(best) > 0:
            return best
        if any(
            (getattr(original, field) or "").strip()
            for field in ("text", "aria_label", "placeholder")
        ):
            return None
        best_distance = math.hypot(center(best)[0] - ox, center(best)[1] - oy)
        return best if best_distance <= 60.0 else None

    async def _settle(self) -> None:
        if self.action_settle_sec > 0:
            await asyncio.sleep(self.action_settle_sec)

    async def _log(
        self,
        *,
        step: int,
        observation: Observation | None,
        system_prompt: str | None,
        goal: str,
        history_count: int,
        is_final_step: bool,
        decision: AgentStepDecision | None,
        ok: bool,
        message: str,
        step_usage: dict[str, float],
        duration_ms: float,
        guardrails: Sequence[str],
        final_answer: str | None = None,
        action_override: str | None = None,
    ) -> None:
        if self.logger is None:
            return
        action_payload = (
            self._decision_payload(decision)
            if decision is not None
            else {"action": action_override or "error"}
        )
        await self.logger.log_step(
            step=step,
            url=observation.url if observation else self.driver.current_url,
            viewport=(
                {
                    "width": observation.viewport_width,
                    "height": observation.viewport_height,
                    "scroll_x": observation.scroll_x,
                    "scroll_y": observation.scroll_y,
                }
                if observation
                else {}
            ),
            dom_snapshot=observation.elements if observation else [],
            screenshot_paths=(
                {
                    "raw": observation.screenshot_path if observation else None,
                    "som": observation.som_screenshot_path if observation else None,
                }
            ),
            prompt_context={
                "goal": goal,
                "system_prompt": system_prompt,
                "history_count": history_count,
                "is_final_step": is_final_step,
            },
            thought=decision.thought if decision else "",
            action=action_payload,
            execution_result={"ok": ok, "message": message},
            usage=step_usage,
            duration_ms=duration_ms,
            final_answer=final_answer,
            guardrails=guardrails,
        )

    # ------------------------------------------------------------------ resume helpers
    @staticmethod
    def _action_signature(
        action: str,
        element_identity: str,
        text: str | None,
        url: str | None,
        scroll_direction: str | None,
    ) -> str:
        if action in {"click", "type_text"} and not element_identity:
            return ""
        return "|".join(
            [
                action,
                element_identity,
                text or "",
                url or "",
                scroll_direction or "",
            ]
        )

    @staticmethod
    def _element_identity(element: DomElement | None) -> str:
        if element is None:
            return ""
        return "|".join(
            [
                element.tag,
                element.text[:80],
                element.aria_label or "",
                element.placeholder or "",
            ]
        )

    def _decision_signature(
        self, decision: AgentStepDecision, observation: Observation
    ) -> str:
        element = next(
            (el for el in observation.elements if el.id == decision.element_id), None
        )
        return self._action_signature(
            decision.action,
            self._element_identity(element),
            decision.text,
            decision.url,
            decision.scroll_direction,
        )

    @classmethod
    def _record_signature(cls, record: dict[str, Any]) -> str:
        action_payload = record.get("chosen_action") or {}
        action = str(action_payload.get("action") or "")
        if action not in {"click", "type_text", "scroll", "navigate"}:
            return ""
        element_id = action_payload.get("element_id")
        element_identity = ""
        if element_id is not None:
            for raw in record.get("dom_snapshot") or []:
                if isinstance(raw, dict) and raw.get("id") == element_id:
                    try:
                        element_identity = cls._element_identity(
                            DomElement.model_validate(raw)
                        )
                    except Exception:
                        element_identity = ""
                    break
        return cls._action_signature(
            action,
            element_identity,
            action_payload.get("text"),
            action_payload.get("target_url"),
            action_payload.get("scroll_direction"),
        )

    def _load_resume_state(
        self,
        records: list[AgentStepRecord],
        history: list[dict[str, Any]],
        completed_signatures: set[str],
        total_usage: dict[str, float],
    ) -> tuple[int, str | None, str | None]:
        """Rebuild prior steps, history, usage, and completed actions from JSONL."""

        assert self.logger is not None
        resumed_from_step = 0
        last_url: str | None = None
        done_answer: str | None = None
        for raw in self.logger.read_records(strict=False):
            try:
                step_no = int(raw.get("step") or 0)
            except (TypeError, ValueError):
                continue
            action_payload = raw.get("chosen_action") or {}
            result_payload = raw.get("execution_result") or {}
            action = action_payload.get("action")
            if action not in {
                "click",
                "type_text",
                "scroll",
                "navigate",
                "wait",
                "done",
                "error",
            }:
                action = "error"
            scroll = action_payload.get("scroll_direction")
            if scroll not in {"up", "down"}:
                scroll = None
            try:
                prior = AgentStepRecord(
                    step=step_no,
                    url=str(raw.get("url") or ""),
                    thought=str(raw.get("thought") or action_payload.get("thought") or ""),
                    action=action,
                    element_id=action_payload.get("element_id"),
                    text=action_payload.get("text"),
                    scroll_direction=scroll,
                    target_url=action_payload.get("target_url"),
                    result_ok=bool(result_payload.get("ok")),
                    result_message=str(result_payload.get("message") or ""),
                    final_answer=raw.get("final_answer"),
                )
            except Exception:
                continue
            records.append(prior)
            resumed_from_step = max(resumed_from_step, step_no)
            history.append(
                {
                    "step": step_no,
                    "action": prior.action,
                    "element_id": prior.element_id,
                    "text": prior.text,
                    "target_url": prior.target_url,
                    "thought": prior.thought,
                    "result_ok": prior.result_ok,
                    "result_message": prior.result_message,
                }
            )
            usage = raw.get("usage") or {}
            if isinstance(usage, dict):
                for key in total_usage:
                    total_usage[key] = round(float(usage.get(key, 0) or 0), 8)
            if prior.url:
                last_url = prior.url
            if prior.result_ok and prior.action != "error":
                signature = self._record_signature(raw)
                if signature:
                    completed_signatures.add(signature)
            if prior.action == "done" and prior.result_ok and prior.final_answer:
                done_answer = prior.final_answer
        return resumed_from_step, last_url, done_answer

    # ------------------------------------------------------------------ run
    async def run(
        self, goal: str, start_url: str, *, resume: bool = False
    ) -> AgentRunResult:
        """Navigate to start_url and run until done, timeout, or hard failure.

        With resume=True and a trajectory logger, prior JSONL records are loaded,
        step numbering and history continue, navigation starts from the last
        recorded URL, and actions already completed are not executed again.
        """

        self._started_at = time.monotonic()
        session_id = self.logger.session_id if self.logger else None
        trajectory_path = str(self.logger.path) if self.logger else None
        total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}
        records: list[AgentStepRecord] = []
        history: list[dict[str, Any]] = []
        seen_loop_keys: set[str] = set()
        completed_signatures: set[str] = set()
        resumed_from_step = 0
        final_answer: str | None = None
        status: RunStatus = "error"
        error: str | None = None
        last_observation: Observation | None = None

        def result() -> AgentRunResult:
            return AgentRunResult(
                status=status,
                final_answer=final_answer,
                steps=list(records),
                input_tokens=int(total_usage["input_tokens"]),
                output_tokens=int(total_usage["output_tokens"]),
                total_tokens=int(total_usage["total_tokens"]),
                cost_usd=round(float(total_usage["cost_usd"]), 8),
                duration_sec=round(self._elapsed(), 3),
                session_id=session_id,
                trajectory_path=trajectory_path,
                error=error,
                resumed_from_step=resumed_from_step,
            )

        navigation_url = start_url
        if resume and self.logger is not None:
            resumed_from_step, last_url, done_answer = self._load_resume_state(
                records, history, completed_signatures, total_usage
            )
            if done_answer is not None:
                final_answer = done_answer
                status = "completed"
                return result()
            if last_url and is_domain_allowed(last_url, self.allowed_domains):
                navigation_url = last_url

        try:
            validate_url(navigation_url, self.allowed_domains)
            await self.driver.goto(navigation_url, allowed_domains=self.allowed_domains)
        except Exception as exc:
            error = f"Initial navigation failed: {type(exc).__name__}: {exc}"
            return result()

        while True:
            step_number = len(records) + 1
            step_started = time.monotonic()
            guardrails: list[str] = []

            if self._remaining() <= 0:
                status = "timeout"
                error = f"Global timeout of {self.timeout_sec:.1f}s exceeded before step {step_number}"
                return result()

            # ---- perceive
            try:
                remaining = self._remaining()
                observation = await asyncio.wait_for(
                    self.perception.observe(step=step_number), timeout=remaining
                )
            except (asyncio.TimeoutError, TimeoutError):
                status = "timeout"
                error = f"Global timeout of {self.timeout_sec:.1f}s exceeded during perception"
                return result()
            except Exception as exc:
                error = f"Perception failed at step {step_number}: {type(exc).__name__}: {exc}"
                return result()
            last_observation = observation

            # ---- loop detection + forced extraction
            current_key = loop_key(observation.url, observation.elements)
            loop_detected = current_key in seen_loop_keys
            if loop_detected:
                guardrails.append("loop_detected")
            else:
                seen_loop_keys.add(current_key)

            step_limit_reached = step_number >= self.max_steps - 1
            if step_limit_reached:
                guardrails.append("step_budget_forced_extraction")
            is_final_step = loop_detected or step_limit_reached
            if loop_detected and not step_limit_reached:
                guardrails.append("forced_extraction_on_loop")

            system_prompt = self.brain.build_system_prompt(
                goal, observation, history, is_final_step=is_final_step
            )

            # ---- decide
            decision: AgentStepDecision | None = None
            step_usage = dict(total_usage)
            try:
                remaining = self._remaining()
                if remaining <= 0:
                    raise asyncio.TimeoutError()
                decision = await asyncio.wait_for(
                    self.brain.decide(
                        goal, observation, history, is_final_step=is_final_step
                    ),
                    timeout=remaining,
                )
            except (asyncio.TimeoutError, TimeoutError):
                status = "timeout"
                error = f"Global timeout of {self.timeout_sec:.1f}s exceeded during model call"
                return result()
            except BrainError as exc:
                usage_now = getattr(self.brain, "last_usage", None) or {}
                step_usage = self._add_usage(total_usage, usage_now)
                total_usage = step_usage
                if is_final_step:
                    guardrails.append("forced_extraction_after_model_error")
                    decision = AgentStepDecision(
                        thought="The model did not return a valid final extraction; ending the run.",
                        action="done",
                        final_answer=(
                            "Unable to produce a valid structured final answer before the "
                            f"step budget/time limit was reached ({exc})."
                        ),
                    )
                else:
                    elapsed_ms = (time.monotonic() - step_started) * 1000
                    message = f"Model decision failed: {exc}"
                    records.append(
                        AgentStepRecord(
                            step=step_number,
                            url=observation.url,
                            thought="(no valid decision)",
                            action="error",
                            result_ok=False,
                            result_message=message[:500],
                        )
                    )
                    history.append(
                        {
                            "step": step_number,
                            "action": "error",
                            "thought": "(no valid decision)",
                            "result_ok": False,
                            "result_message": message[:300],
                        }
                    )
                    await self._log(
                        step=step_number,
                        observation=observation,
                        system_prompt=system_prompt,
                        goal=goal,
                        history_count=len(history) - 1,
                        is_final_step=is_final_step,
                        decision=None,
                        ok=False,
                        message=message[:500],
                        step_usage=step_usage,
                        duration_ms=elapsed_ms,
                        guardrails=guardrails,
                        action_override="error",
                    )
                    if len(records) >= self.max_steps:
                        status = "step_budget_exhausted"
                        error = message
                        return result()
                    continue

            assert decision is not None
            usage_now = getattr(self.brain, "last_usage", None) or {}
            step_usage = self._add_usage(total_usage, usage_now)
            total_usage = step_usage

            # ---- execute
            ok: bool
            message: str
            repeat_signature = (
                self._decision_signature(decision, observation)
                if resume and decision.action != "done"
                else ""
            )
            if repeat_signature and repeat_signature in completed_signatures:
                guardrails.append("skipped_completed_action")
                ok = True
                message = "Skipped: action already completed in an earlier session"
                seen_loop_keys.discard(current_key)
            else:
                try:
                    remaining = self._remaining()
                    if remaining <= 0:
                        raise asyncio.TimeoutError()
                    ok, message = await asyncio.wait_for(
                        self._execute_action(decision, observation), timeout=remaining
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    status = "timeout"
                    error = f"Global timeout of {self.timeout_sec:.1f}s exceeded during action"
                    return result()

            elapsed_ms = (time.monotonic() - step_started) * 1000
            records.append(
                self._new_record(
                    step=step_number,
                    observation=observation,
                    decision=decision,
                    ok=ok,
                    message=message,
                )
            )
            history.append(
                {
                    "step": step_number,
                    "action": decision.action,
                    "element_id": decision.element_id,
                    "text": decision.text,
                    "target_url": decision.url,
                    "thought": decision.thought,
                    "result_ok": ok,
                    "result_message": message,
                }
            )
            await self._log(
                step=step_number,
                observation=observation,
                system_prompt=system_prompt,
                goal=goal,
                history_count=len(history) - 1,
                is_final_step=is_final_step,
                decision=decision,
                ok=ok,
                message=message,
                step_usage=step_usage,
                duration_ms=elapsed_ms,
                guardrails=guardrails,
                final_answer=decision.final_answer,
            )

            if decision.action == "done":
                final_answer = decision.final_answer
                status = "completed"
                return result()

            if not ok and is_final_step:
                # Forced final actions cannot run; finish with whatever the model supplied.
                final_answer = decision.final_answer or (
                    "The final permitted action failed, so no final answer was produced."
                )
                status = "completed"
                return result()

    @staticmethod
    def _add_usage(
        total_usage: dict[str, float], usage_now: dict[str, Any]
    ) -> dict[str, float]:
        """Add one model call's usage to the running totals."""

        return {
            key: round(float(total_usage.get(key, 0)) + float(usage_now.get(key, 0) or 0), 8)
            for key in total_usage
        }


async def run_agent_loop(
    *,
    goal: str,
    start_url: str,
    allowed_domains: Sequence[str] | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    output_dir: str | Path = "runs",
    session_id: str | None = None,
    brain: Brain | None = None,
    driver: BrowserDriver | None = None,
    logger: TrajectoryLogger | None = None,
    interlock: HumanInterlock | None = None,
    include_screenshot: bool = True,
    headless: bool = True,
    user_data_dir: str | Path | None = None,
    no_sandbox: bool = False,
    resume: bool = False,
    rate_limiter: Any | None = None,
) -> AgentRunResult:
    """Create the standard components and run one complete agent session."""

    import uuid

    owns_driver = driver is None
    domains = list(allowed_domains if allowed_domains is not None else (driver.allowed_domains if driver else []))
    if driver is None:
        driver = BrowserDriver(
            headless=headless,
            user_data_dir=user_data_dir,
            allowed_domains=domains,
            no_sandbox=no_sandbox,
            rate_limiter=rate_limiter,
        )

    session = session_id or uuid.uuid4().hex
    run_dir = Path(output_dir) / session
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logger or TrajectoryLogger(run_dir / "trajectory.jsonl", session_id=session)
    if logger.session_id != session:
        logger.session_id = session

    try:
        await driver.start()
        perception = Perception(
            driver, run_dir, include_screenshot=include_screenshot
        )
        if brain is None:
            brain = Brain(
                BrainConfig.from_env(include_screenshot=include_screenshot),
                allowed_domains=domains,
            )
        executor = AgentExecutor(
            driver,
            perception,
            brain,
            logger=logger,
            allowed_domains=domains,
            max_steps=max_steps,
            timeout_sec=timeout_sec,
            interlock=interlock,
        )
        result = await executor.run(goal, start_url, resume=resume)
        result.session_id = logger.session_id
        result.trajectory_path = str(logger.path)
        return result
    finally:
        if owns_driver:
            await driver.close()
