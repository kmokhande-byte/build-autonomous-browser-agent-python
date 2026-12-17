"""Concurrent multi-session execution with per-domain rate limiting."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Sequence
from urllib.parse import urlparse

from .driver import normalize_domain
from .executor import AgentRunResult, run_agent_loop


class DomainRateLimiter:
    """Space requests per domain and cap in-flight requests per domain."""

    def __init__(
        self,
        *,
        min_interval_sec: float = 1.0,
        max_concurrent_per_domain: int = 1,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if min_interval_sec < 0:
            raise ValueError("min_interval_sec must be >= 0")
        if max_concurrent_per_domain < 1:
            raise ValueError("max_concurrent_per_domain must be >= 1")
        self.min_interval_sec = min_interval_sec
        self.max_concurrent_per_domain = max_concurrent_per_domain
        self._clock = clock
        self._sleep = sleep
        self._locks: dict[str, asyncio.Lock] = {}
        self._next_allowed: dict[str, float] = {}
        self._semaphores: dict[str, asyncio.Semaphore] = {}

    @staticmethod
    def domain_for(url_or_host: str) -> str:
        value = (url_or_host or "").strip()
        if "://" in value:
            return normalize_domain(urlparse(value).hostname or "")
        return normalize_domain(value)

    def _semaphore(self, domain: str) -> asyncio.Semaphore:
        semaphore = self._semaphores.get(domain)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self.max_concurrent_per_domain)
            self._semaphores[domain] = semaphore
        return semaphore

    def _lock(self, domain: str) -> asyncio.Lock:
        lock = self._locks.get(domain)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[domain] = lock
        return lock

    async def reserve(self, url_or_host: str) -> float:
        """Reserve the next slot for a domain and return the delay applied."""

        domain = self.domain_for(url_or_host) or "_"
        async with self._lock(domain):
            now = self._clock()
            scheduled = max(now, self._next_allowed.get(domain, 0.0))
            self._next_allowed[domain] = scheduled + self.min_interval_sec
            delay = max(0.0, scheduled - now)
        if delay > 0:
            await self._sleep(delay)
        return delay

    @asynccontextmanager
    async def limit(self, url_or_host: str) -> AsyncIterator[None]:
        domain = self.domain_for(url_or_host) or "_"
        async with self._semaphore(domain):
            await self.reserve(url_or_host)
            yield


@dataclass(slots=True)
class SessionSpec:
    """One agent session to run as part of a batch."""

    session_id: str
    goal: str
    start_url: str
    allowed_domains: Sequence[str] | None = None
    max_steps: int = 20
    timeout_sec: float = 180.0
    output_dir: str | Path | None = None
    resume: bool = False


@dataclass(slots=True)
class SessionOutcome:
    session_id: str
    ok: bool
    result: AgentRunResult | None = None
    error: str | None = None


SessionRunner = Callable[[SessionSpec], Awaitable[AgentRunResult]]


class SessionManager:
    """Run multiple agent sessions concurrently under one domain rate limiter."""

    def __init__(
        self,
        *,
        max_concurrency: int = 3,
        rate_limiter: DomainRateLimiter | None = None,
        brain_factory: Callable[[SessionSpec], Any] | None = None,
        output_dir: str | Path = "runs",
        headless: bool = True,
        no_sandbox: bool = False,
        include_screenshot: bool = True,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.max_concurrency = max_concurrency
        self.rate_limiter = rate_limiter or DomainRateLimiter()
        self.brain_factory = brain_factory
        self.output_dir = Path(output_dir)
        self.headless = headless
        self.no_sandbox = no_sandbox
        self.include_screenshot = include_screenshot

    async def _default_runner(self, spec: SessionSpec) -> AgentRunResult:
        brain = self.brain_factory(spec) if self.brain_factory else None
        return await run_agent_loop(
            goal=spec.goal,
            start_url=spec.start_url,
            allowed_domains=list(spec.allowed_domains or []),
            max_steps=spec.max_steps,
            timeout_sec=spec.timeout_sec,
            output_dir=spec.output_dir or self.output_dir,
            session_id=spec.session_id,
            brain=brain,
            headless=self.headless,
            no_sandbox=self.no_sandbox,
            include_screenshot=self.include_screenshot,
            resume=spec.resume,
            rate_limiter=self.rate_limiter,
        )

    async def run_all(
        self,
        specs: Sequence[SessionSpec],
        *,
        runner: SessionRunner | None = None,
    ) -> dict[str, SessionOutcome]:
        """Run all specs with bounded concurrency; one failure does not stop others."""

        ids = [spec.session_id for spec in specs]
        if len(ids) != len(set(ids)):
            raise ValueError("Session ids must be unique within a batch")
        semaphore = asyncio.Semaphore(self.max_concurrency)
        run_one = runner or self._default_runner

        async def execute(spec: SessionSpec) -> SessionOutcome:
            async with semaphore:
                try:
                    result = await run_one(spec)
                except Exception as exc:
                    return SessionOutcome(
                        session_id=spec.session_id,
                        ok=False,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                return SessionOutcome(
                    session_id=spec.session_id, ok=True, result=result
                )

        outcomes = await asyncio.gather(*(execute(spec) for spec in specs))
        return {outcome.session_id: outcome for outcome in outcomes}
