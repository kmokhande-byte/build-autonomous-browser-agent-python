"""Scheduler payload adapters for Buffer, Publer, and FeedHive.

Adapters are optional and only activate when their credentials are explicitly
present in the environment. Payload documents never include tokens.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx


class PublisherError(RuntimeError):
    """Raised when scheduler credentials are missing or a publish call fails."""


SCHEDULER_REQUIRED_ENV: dict[str, tuple[str, ...]] = {
    "buffer": ("BUFFER_ACCESS_TOKEN", "BUFFER_PROFILE_IDS"),
    "publer": ("PUBLER_API_KEY", "PUBLER_ACCOUNT_IDS", "PUBLER_WORKSPACE_ID"),
    "feedhive": ("FEEDHIVE_API_KEY", "FEEDHIVE_CHANNEL_IDS", "FEEDHIVE_WORKSPACE_ID"),
}

SCHEDULER_DEFAULT_BASE_URL: dict[str, str] = {
    "buffer": "https://api.bufferapp.com",
    "publer": "https://app.publer.io",
    "feedhive": "https://api.feedhive.com",
}

SCHEDULER_ENDPOINTS: dict[str, str] = {
    "buffer": "/1/updates/create.json",
    "publer": "/api/v1/posts/schedule",
    "feedhive": "/v1/posts/schedule",
}

SCHEDULERS = tuple(SCHEDULER_REQUIRED_ENV)


def _split_ids(raw: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in (raw or "").split(",") if part.strip())


def _draft_text(draft: Mapping[str, Any]) -> tuple[str, str, str]:
    title = str(draft.get("title") or "").strip()
    link = str(
        draft.get("handoff_link")
        or draft.get("discussion_url")
        or draft.get("url")
        or ""
    ).strip()
    if draft.get("handoff_text"):
        return title, link, str(draft["handoff_text"]).strip()
    body = str(draft.get("suggested_post") or draft.get("summary") or "").strip()
    hashtags = [str(tag).strip() for tag in (draft.get("hashtags") or []) if str(tag).strip()]
    tags = " ".join(tag if tag.startswith("#") else f"#{tag}" for tag in hashtags)
    text = f"{body}\n\n{tags}".strip() if tags and tags not in body else body
    return title, link, text


@dataclass(slots=True)
class SchedulerAdapter:
    """Build scheduler-specific payloads and optionally publish them."""

    scheduler: str
    account_ids: tuple[str, ...]
    access_token: str
    workspace_id: str | None = None
    base_url: str | None = None

    def __post_init__(self) -> None:
        name = self.scheduler.strip().lower()
        if name not in SCHEDULER_REQUIRED_ENV:
            raise PublisherError(
                f"Unsupported scheduler: {self.scheduler!r}. Choose one of {', '.join(SCHEDULERS)}"
            )
        self.scheduler = name
        if not self.access_token:
            raise PublisherError(f"{name} access token is required")
        if not self.account_ids:
            raise PublisherError(f"{name} account/profile ids are required")
        if name in {"publer", "feedhive"} and not self.workspace_id:
            raise PublisherError(f"{name} workspace id is required")
        self.base_url = (self.base_url or SCHEDULER_DEFAULT_BASE_URL[name]).rstrip("/")

    @classmethod
    def from_env(
        cls,
        scheduler: str,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> "SchedulerAdapter":
        name = scheduler.strip().lower()
        if name not in SCHEDULER_REQUIRED_ENV:
            raise PublisherError(
                f"Unsupported scheduler: {scheduler!r}. Choose one of {', '.join(SCHEDULERS)}"
            )
        env = os.environ if environ is None else environ
        missing = [var for var in SCHEDULER_REQUIRED_ENV[name] if not env.get(var)]
        if missing:
            raise PublisherError(
                f"{name} credentials are not set; required: {', '.join(missing)}"
            )
        prefix = name.upper()
        token_var, ids_var = SCHEDULER_REQUIRED_ENV[name][0], SCHEDULER_REQUIRED_ENV[name][1]
        workspace = env.get(f"{prefix}_WORKSPACE_ID") if name != "buffer" else None
        base_url = env.get(f"{prefix}_BASE_URL") or SCHEDULER_DEFAULT_BASE_URL[name]
        return cls(
            scheduler=name,
            account_ids=_split_ids(env.get(ids_var)),
            access_token=env[token_var],
            workspace_id=workspace,
            base_url=base_url,
        )

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}{SCHEDULER_ENDPOINTS[self.scheduler]}"

    def headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }
        if self.scheduler == "publer":
            headers["Publer-Workspace-Id"] = self.workspace_id or ""
        elif self.scheduler == "feedhive":
            headers["X-Workspace-Id"] = self.workspace_id or ""
        return headers

    def build_payload(self, draft: Mapping[str, Any]) -> dict[str, Any]:
        title, link, text = _draft_text(draft)
        if self.scheduler == "buffer":
            return {
                "text": text,
                "profile_ids": list(self.account_ids),
                "link": link,
            }
        if self.scheduler == "publer":
            return {
                "title": title,
                "text": text,
                "link": link,
                "account_ids": list(self.account_ids),
                "workspace_id": self.workspace_id,
            }
        return {
            "title": title,
            "content": text,
            "link": link,
            "channel_ids": list(self.account_ids),
            "workspace_id": self.workspace_id,
        }

    def build_payloads(self, drafts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [self.build_payload(draft) for draft in drafts]

    def payload_document(self, drafts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "scheduler": self.scheduler,
            "endpoint": self.endpoint,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "payloads": self.build_payloads(drafts),
        }

    async def publish(
        self,
        drafts: Sequence[Mapping[str, Any]],
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_sec: float = 30.0,
    ) -> list[dict[str, Any]]:
        """POST each payload to the scheduler API. Requires configured credentials."""

        results: list[dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=timeout_sec, transport=transport) as client:
            for payload in self.build_payloads(drafts):
                try:
                    response = await client.post(
                        self.endpoint, json=payload, headers=self.headers()
                    )
                except httpx.HTTPError as exc:
                    raise PublisherError(
                        f"{self.scheduler} publish request failed: {exc}"
                    ) from exc
                if response.status_code >= 400:
                    body = response.text.replace("\n", " ")[:300]
                    raise PublisherError(
                        f"{self.scheduler} API error {response.status_code}: {body}"
                    )
                results.append(
                    {
                        "status_code": response.status_code,
                        "payload": payload,
                        "response": _safe_json(response),
                    }
                )
        return results


def _safe_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return response.text[:300]


def write_payload_document(
    adapter: SchedulerAdapter,
    drafts: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Write the scheduler payload document to disk (without credentials)."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = adapter.payload_document(drafts)
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
