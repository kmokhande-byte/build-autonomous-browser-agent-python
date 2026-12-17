#!/usr/bin/env python3
"""Research trending Hacker News discussions and export social-post drafts.

The agent researches the front page, opens the top discussions, and returns a
structured final answer. This script validates that answer and writes:

- drafts/posts_<UTC timestamp>.json
- drafts/posts_<UTC timestamp>.csv

Each row contains a ready-to-schedule ``suggested_post`` plus source fields for
Buffer, Publer, or FeedHive API handoff.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import BaseModel, Field, field_validator  # noqa: E402
from src.brain import Brain, BrainConfig, BrainError, extract_json_object  # noqa: E402
from src.executor import AgentRunResult, HumanInterlock, run_agent_loop  # noqa: E402
from src.memory import ResearchMemory  # noqa: E402
from src.publishers import (  # noqa: E402
    PublisherError,
    SchedulerAdapter,
    write_payload_document,
)
from src.schemas import AgentStepDecision  # noqa: E402
from src.perception import Observation  # noqa: E402

DEFAULT_START_URL = "https://news.ycombinator.com/"
DRAFT_COUNT = 3
TOPIC_LIMIT = 280


class SocialDraft(BaseModel):
    """One source discussion and its ready-to-edit social post."""

    rank: int = Field(default=1, ge=1)
    title: str
    url: str
    discussion_url: str = ""
    summary: str = ""
    key_arguments: list[str] = Field(default_factory=list)
    suggested_post: str
    hashtags: list[str] = Field(default_factory=list)

    @field_validator("key_arguments", mode="before")
    @classmethod
    def _coerce_arguments(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            parts = value.splitlines() if "\n" in value else value.split(";")
            return [part.strip(" -•\t") for part in parts if part.strip(" -•\t")]
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value)]

    @field_validator("hashtags", mode="before")
    @classmethod
    def _coerce_hashtags(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw = value.replace(",", " ").split()
        elif isinstance(value, (list, tuple)):
            raw = [str(item) for item in value]
        else:
            raw = [str(value)]
        tags: list[str] = []
        for item in raw:
            tag = item.strip().lstrip("#").replace(" ", "")
            if tag:
                tags.append(f"#{tag}")
        return tags

    @property
    def handoff_text(self) -> str:
        """Post body with hashtags, suitable for a scheduling API's text field."""

        return " ".join(part for part in [self.suggested_post.strip(), " ".join(self.hashtags)] if part)

    @property
    def handoff_link(self) -> str:
        """Primary link to attach to the scheduled post."""

        return self.url or self.discussion_url


def build_goal(start_url: str, topic: str, count: int = DRAFT_COUNT) -> str:
    return (
        f"Research {topic} on Hacker News at {start_url}. "
        f"Identify the top {count} technology discussions currently on the page. "
        "Open each discussion's comments page on news.ycombinator.com to understand the "
        "arguments; do not follow links to other domains. For each discussion collect: "
        "the exact title, the external article URL if visible (otherwise the discussion "
        "URL), the HN comments URL, a two-sentence summary, 2-4 concrete key arguments "
        "from the thread, and a ready-to-edit social post of at most "
        f"{TOPIC_LIMIT} characters that explains why builders should care. "
        "When finished, choose action=done and set final_answer to a JSON object with "
        "this exact shape: "
        '{"drafts":[{"rank":1,"title":"...","url":"https://...",'
        '"discussion_url":"https://news.ycombinator.com/item?id=...",'
        '"summary":"...","key_arguments":["...","..."],'
        '"suggested_post":"...","hashtags":["#Topic","#Tech"]}]}. '
        f"Include exactly {count} drafts ordered by rank. Do not wrap the JSON in markdown."
    )


def _as_draft(item: dict[str, Any], fallback_rank: int) -> SocialDraft:
    data = dict(item)
    data.setdefault("rank", fallback_rank)
    title = str(data.get("title") or "").strip()
    url = str(data.get("url") or data.get("discussion_url") or "").strip()
    discussion_url = str(
        data.get("discussion_url") or data.get("hn_url") or data.get("comments_url") or ""
    ).strip()
    summary = str(data.get("summary") or data.get("why_it_matters") or "").strip()
    post = str(data.get("suggested_post") or data.get("post") or data.get("draft") or "").strip()
    if not post:
        post = f"{title}\n\n{summary}".strip()[:TOPIC_LIMIT]
    data.update(
        {
            "title": title,
            "url": url,
            "discussion_url": discussion_url,
            "summary": summary,
            "suggested_post": post[:TOPIC_LIMIT],
        }
    )
    return SocialDraft.model_validate(data)


def extract_drafts(final_answer: str, count: int = DRAFT_COUNT) -> list[SocialDraft]:
    """Validate the agent's final answer into at most *count* ranked drafts."""

    payload = extract_json_object(final_answer)
    raw = payload.get("drafts") or payload.get("posts") or payload.get("discussions")
    if raw is None and ("title" in payload or "suggested_post" in payload):
        raw = [payload]
    if not isinstance(raw, list) or not raw:
        raise ValueError("Final answer did not contain a non-empty 'drafts' list")

    drafts: list[SocialDraft] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Draft {index} is not a JSON object")
        draft = _as_draft(item, index)
        if not draft.title or not (draft.url or draft.discussion_url):
            raise ValueError(f"Draft {index} is missing a title or URL")
        drafts.append(draft)

    drafts.sort(key=lambda draft: draft.rank)
    for rank, draft in enumerate(drafts, start=1):
        draft.rank = rank
    return drafts[:count]


def export_drafts(
    drafts: Sequence[SocialDraft],
    output_dir: str | Path = "drafts",
    *,
    generated_at: datetime | None = None,
    topic: str = "Hacker News technology discussions",
) -> tuple[Path, Path]:
    """Write the JSON and CSV handoff files; return their paths."""

    moment = generated_at or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    stamp = moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"posts_{stamp}.json"
    csv_path = directory / f"posts_{stamp}.csv"

    payload = {
        "generated_at": moment.astimezone(timezone.utc).isoformat(),
        "source": "Hacker News",
        "topic": topic,
        "count": len(drafts),
        "drafts": [
            {
                **draft.model_dump(),
                "handoff_text": draft.handoff_text,
                "handoff_link": draft.handoff_link,
            }
            for draft in drafts
        ],
        "handoff": {
            "targets": ["buffer", "publer", "feedhive"],
            "text_field": "handoff_text",
            "link_field": "handoff_link",
            "note": "Drafts are for review before scheduling; no post is published automatically.",
        },
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fieldnames = [
        "rank",
        "title",
        "url",
        "discussion_url",
        "summary",
        "key_arguments",
        "suggested_post",
        "hashtags",
        "handoff_text",
        "handoff_link",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for draft in drafts:
            writer.writerow(
                {
                    "rank": draft.rank,
                    "title": draft.title,
                    "url": draft.url,
                    "discussion_url": draft.discussion_url,
                    "summary": draft.summary,
                    "key_arguments": " | ".join(draft.key_arguments),
                    "suggested_post": draft.suggested_post,
                    "hashtags": " ".join(draft.hashtags),
                    "handoff_text": draft.handoff_text,
                    "handoff_link": draft.handoff_link,
                }
            )
    return json_path, csv_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Research Hacker News trends and export social post drafts."
    )
    parser.add_argument("--start-url", default=DEFAULT_START_URL)
    parser.add_argument(
        "--topic", default="the most important technology discussions for builders"
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic", "gemini", "ollama", "vllm"],
        default=None,
        help="Model provider (defaults to AGENT_LLM_PROVIDER or ollama).",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--output-dir", default=os.getenv("AGENT_DRAFTS_DIR", "drafts")
    )
    parser.add_argument("--run-dir", default=os.getenv("AGENT_RUN_DIR", "runs"))
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--user-data-dir", default=os.getenv("BROWSER_USER_DATA_DIR") or None)
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("BROWSER_HEADLESS", "true").lower() not in {"0", "false", "no"},
    )
    parser.add_argument(
        "--screenshot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Attach the SoM screenshot to model calls (use --no-screenshot for text-only models).",
    )
    parser.add_argument(
        "--approve-state-changes",
        action="store_true",
        help="Ask for terminal confirmation before every click and text entry.",
    )
    parser.add_argument(
        "--scheduler",
        choices=["buffer", "publer", "feedhive"],
        default=None,
        help="Emit scheduler-ready payloads (requires that scheduler's credentials in env).",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Also POST drafts to --scheduler (requires explicit credentials; irreversible).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the existing trajectory for --session-id without repeating completed actions.",
    )
    parser.add_argument(
        "--memory",
        default=os.getenv("AGENT_MEMORY_PATH", ""),
        help="Research memory JSON path (default: <run-dir>/research_memory.json).",
    )
    parser.add_argument("--no-sandbox", action="store_true")
    return parser


def _terminal_interlock() -> HumanInterlock:
    async def interlock(
        action: str, decision: AgentStepDecision, observation: Observation
    ) -> bool:
        detail = f"element {decision.element_id}" if decision.element_id else ""
        if decision.text:
            detail += f" text={decision.text[:80]!r}"
        prompt = f"\nApprove {action} {detail} on {observation.url}? [y/N] "
        answer = await asyncio.to_thread(input, prompt)
        return answer.strip().lower() in {"y", "yes"}

    return interlock


async def _run(args: argparse.Namespace) -> int:
    parsed = urlparse(args.start_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        print(f"Invalid --start-url: {args.start_url!r}", file=sys.stderr)
        return 2
    allowed_domains = [parsed.hostname]
    goal = build_goal(args.start_url, args.topic)
    memory = ResearchMemory(args.memory or Path(args.run_dir) / "research_memory.json")
    memory_context = memory.context()
    if memory_context:
        goal = f"{goal}\n\n{memory_context}"

    try:
        config = BrainConfig.from_env(
            provider=args.provider, model=args.model, include_screenshot=args.screenshot
        )
        fallbacks = BrainConfig.fallback_configs_from_env(config.provider)
        brain = Brain(config, allowed_domains=allowed_domains, fallbacks=fallbacks)
    except BrainError as exc:
        print(f"Model configuration error: {exc}", file=sys.stderr)
        return 2

    interlock = _terminal_interlock() if args.approve_state_changes else None
    result: AgentRunResult = await run_agent_loop(
        goal=goal,
        start_url=args.start_url,
        allowed_domains=allowed_domains,
        max_steps=args.max_steps,
        timeout_sec=args.timeout,
        output_dir=args.run_dir,
        session_id=args.session_id,
        brain=brain,
        interlock=interlock,
        include_screenshot=args.screenshot,
        headless=args.headless,
        user_data_dir=args.user_data_dir,
        no_sandbox=args.no_sandbox,
        resume=args.resume,
    )

    print(
        f"Run {result.session_id}: status={result.status}, steps={len(result.steps)}, "
        f"tokens={result.total_tokens}, cost_usd={result.cost_usd:.6f}, "
        f"trajectory={result.trajectory_path}"
    )
    if result.status != "completed" or not result.final_answer:
        print(f"No drafts exported: {result.error or result.status}", file=sys.stderr)
        return 1

    try:
        drafts = extract_drafts(result.final_answer)
    except Exception as exc:
        print(f"Could not parse the agent's final answer into drafts: {exc}", file=sys.stderr)
        return 1

    fresh_drafts = [draft for draft in drafts if not memory.has_draft(draft.model_dump())]
    skipped = len(drafts) - len(fresh_drafts)
    if skipped:
        print(f"Skipped {skipped} draft(s) already in research memory: {memory.path}")
    if not fresh_drafts:
        print("No new drafts to export.")
        return 0
    memory.remember_drafts([draft.model_dump() for draft in fresh_drafts])
    drafts = fresh_drafts

    json_path, csv_path = export_drafts(drafts, args.output_dir, topic=args.topic)
    print(f"Exported {len(drafts)} drafts:\n  {json_path}\n  {csv_path}")
    for draft in drafts:
        print(f"  {draft.rank}. {draft.title} — {draft.handoff_link}")

    if args.publish and not args.scheduler:
        print("--publish requires --scheduler", file=sys.stderr)
        return 2
    if args.scheduler:
        payload_drafts = [
            {
                **draft.model_dump(),
                "handoff_text": draft.handoff_text,
                "handoff_link": draft.handoff_link,
            }
            for draft in drafts
        ]
        try:
            adapter = SchedulerAdapter.from_env(args.scheduler)
        except PublisherError as exc:
            print(f"Scheduler not configured: {exc}", file=sys.stderr)
            return 2
        payload_path = write_payload_document(
            adapter,
            payload_drafts,
            Path(json_path).with_name(f"{Path(json_path).stem}.{args.scheduler}_payloads.json"),
        )
        print(f"Scheduler payloads ({args.scheduler}): {payload_path}")
        if args.publish:
            try:
                responses = await adapter.publish(payload_drafts)
            except PublisherError as exc:
                print(f"Publish failed: {exc}", file=sys.stderr)
                return 1
            print(f"Published {len(responses)} drafts via {args.scheduler}")
    return 0


def main() -> None:
    args = _build_parser().parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
