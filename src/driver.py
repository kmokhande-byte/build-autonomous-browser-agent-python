"""Async Playwright driver with optional persistent profile and stealth args."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Iterable, Sequence
from urllib.parse import urlparse

from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    async_playwright,
)

STEALTH_ARGS: tuple[str, ...] = (
    "--disable-blink-features=AutomationControlled",
    "--start-maximized",
)
DEFAULT_VIEWPORT = {"width": 1280, "height": 800}
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class DomainNotAllowedError(ValueError):
    """Raised when a URL falls outside the configured domain allowlist."""


def normalize_domain(value: str) -> str:
    """Turn a configured domain (or URL) into a bare lowercase hostname."""

    value = value.strip().lower()
    if not value:
        return ""
    if "://" in value:
        value = urlparse(value).hostname or ""
    value = value.removeprefix("*.").lstrip(".").rstrip(".")
    return value


def is_domain_allowed(url: str, allowed_domains: Iterable[str] | None) -> bool:
    """Return True when *url* is http(s) and its host is allowlisted.

    An empty allowlist means unrestricted browsing. Entries match the host
    itself and any subdomain (``example.com`` allows ``news.example.com``).
    """

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    allowed = [normalize_domain(item) for item in (allowed_domains or [])]
    allowed = [item for item in allowed if item]
    if not allowed:
        return True
    host = parsed.hostname.lower().rstrip(".")
    return any(host == domain or host.endswith(f".{domain}") for domain in allowed)


def validate_url(url: str, allowed_domains: Iterable[str] | None) -> str:
    """Validate a URL and raise a descriptive error when it is not permitted."""

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Only absolute http(s) URLs are supported, got: {url!r}")
    if not is_domain_allowed(url, allowed_domains):
        raise DomainNotAllowedError(
            f"Domain {parsed.hostname!r} is not in the allowlist "
            f"({', '.join(sorted({normalize_domain(d) for d in (allowed_domains or [])}))})"
        )
    return url


class BrowserDriver:
    """Own one Playwright browser/page pair and expose a small async surface."""

    def __init__(
        self,
        *,
        headless: bool = True,
        user_data_dir: str | Path | None = None,
        viewport_width: int = DEFAULT_VIEWPORT["width"],
        viewport_height: int = DEFAULT_VIEWPORT["height"],
        allowed_domains: Sequence[str] | None = None,
        extra_args: Sequence[str] | None = None,
        navigation_timeout_ms: int = 30_000,
        action_timeout_ms: int = 10_000,
        no_sandbox: bool = False,
        rate_limiter: object | None = None,
    ) -> None:
        self.headless = headless
        self.rate_limiter = rate_limiter
        self.user_data_dir = Path(user_data_dir).expanduser() if user_data_dir else None
        self.viewport = {"width": viewport_width, "height": viewport_height}
        self.allowed_domains = list(allowed_domains or [])
        self.extra_args = list(extra_args or [])
        self.navigation_timeout_ms = navigation_timeout_ms
        self.action_timeout_ms = action_timeout_ms
        self.no_sandbox = no_sandbox

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._owns_browser = False

    @property
    def page(self) -> Page:
        if self._page is None:
            raise RuntimeError("BrowserDriver.start() must be awaited before using the page")
        return self._page

    @property
    def context(self) -> BrowserContext:
        if self._context is None:
            raise RuntimeError("BrowserDriver.start() must be awaited first")
        return self._context

    @property
    def current_url(self) -> str:
        return self._page.url if self._page is not None else ""

    def _launch_args(self) -> list[str]:
        args = [*STEALTH_ARGS, *self.extra_args]
        if self.no_sandbox and "--no-sandbox" not in args:
            args.append("--no-sandbox")
        return args

    async def start(self) -> "BrowserDriver":
        """Start Playwright and open a page (persistent context when configured)."""

        if self._page is not None:
            return self

        self._playwright = await async_playwright().start()
        try:
            args = self._launch_args()
            if self.user_data_dir is not None:
                self.user_data_dir.mkdir(parents=True, exist_ok=True)
                self._context = await self._playwright.chromium.launch_persistent_context(
                    str(self.user_data_dir),
                    headless=self.headless,
                    args=args,
                    viewport=self.viewport,
                    user_agent=DEFAULT_USER_AGENT,
                    accept_downloads=False,
                )
                self._page = (
                    self._context.pages[0]
                    if self._context.pages
                    else await self._context.new_page()
                )
                self._owns_browser = False
            else:
                self._browser = await self._playwright.chromium.launch(
                    headless=self.headless,
                    args=args,
                )
                self._context = await self._browser.new_context(
                    viewport=self.viewport,
                    user_agent=DEFAULT_USER_AGENT,
                    accept_downloads=False,
                )
                self._page = await self._context.new_page()
                self._owns_browser = True

            self._page.set_default_navigation_timeout(self.navigation_timeout_ms)
            self._page.set_default_timeout(self.action_timeout_ms)
            return self
        except Exception:
            await self.close()
            raise

    async def goto(
        self,
        url: str,
        *,
        allowed_domains: Iterable[str] | None = None,
        wait_until: str = "domcontentloaded",
        timeout_ms: int | None = None,
    ) -> str:
        """Navigate after validating the destination, then validate redirects."""

        domains = self.allowed_domains if allowed_domains is None else list(allowed_domains)
        validate_url(url, domains)
        page = self.page
        limiter = self.rate_limiter
        if limiter is not None:
            async with limiter.limit(url):  # type: ignore[attr-defined]
                await page.goto(
                    url,
                    wait_until=wait_until,
                    timeout=timeout_ms or self.navigation_timeout_ms,
                )
        else:
            await page.goto(
                url,
                wait_until=wait_until,
                timeout=timeout_ms or self.navigation_timeout_ms,
            )
        final_url = page.url
        try:
            validate_url(final_url, domains)
        except DomainNotAllowedError:
            await page.goto("about:blank")
            raise
        return final_url

    async def screenshot(self, path: str | Path | None = None) -> Path:
        """Capture the current viewport and return the PNG path."""

        if path is None:
            handle = tempfile.NamedTemporaryFile(prefix="agent_shot_", suffix=".png", delete=False)
            handle.close()
            destination = Path(handle.name)
        else:
            destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        await self.page.screenshot(
            path=str(destination),
            type="png",
            full_page=False,
            animations="disabled",
        )
        return destination

    async def close(self) -> None:
        """Close the context/browser and stop Playwright; safe to call twice."""

        context, self._context = self._context, None
        browser, self._browser = self._browser, None
        owns_browser, self._owns_browser = self._owns_browser, False
        playwright, self._playwright = self._playwright, None
        self._page = None

        if context is not None:
            try:
                await context.close()
            except Exception:
                pass
        if browser is not None and owns_browser:
            try:
                await browser.close()
            except Exception:
                pass
        if playwright is not None:
            try:
                await playwright.stop()
            except Exception:
                pass

    async def __aenter__(self) -> "BrowserDriver":
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()
